r"""
A measured value against its bound, named in the failure.
"""

from __future__ import annotations

import operator

OPS = {"<=": operator.le, "<": operator.lt, ">=": operator.ge, ">": operator.gt, "==": operator.eq}


def assert_cmp(key: str, measured: object, bound: object, op: str = "<=", note: str = "") -> None:
    """
    Asserts measured op bound; a NaN fails every comparison.
    Args:
        - key: a stable name for the value, e.g. "gn.hartley.b1.mahalanobis2"
        - measured: the measured value
        - bound: the bound
        - op: <=, <, >=, > or ==
        - note: what was measured, in a few words
    """
    if op not in OPS:
        raise ValueError(f"op must be one of {tuple(OPS)}, got {op!r}")
    assert OPS[op](measured, bound), f"{key}: {measured!r} {op} {bound!r} fails ({note})"
