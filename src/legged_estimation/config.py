r"""
Strict reading of the repository's YAML files: a duplicate key, a missing key, an unknown key or a number that YAML 1.1
reads as a string is an error that names the file and the key.

PyYAML implements YAML 1.1, where 1e-3 is the string "1e-3", and a value that silently became a string is what this
module stops. Floats are written with a decimal point and a signed exponent (1.0e-3). Nothing has a default: every
setting is written in a file, with its provenance in a comment beside it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$|^[+-]?(inf|nan)$", re.IGNORECASE)


class _StrictLoader(yaml.SafeLoader):
    """
    A safe loader that refuses duplicate keys.
    """

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        keys = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in keys:
                raise ValueError(f"duplicate key {key!r} at {key_node.start_mark}")
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


def _refuse_numeric_strings(tree: Any, where: str) -> None:
    """
    Raises on a string that reads as a number, which YAML 1.1 produces from 1e-3 or inf written by hand (.inf and .nan
    are YAML's own spellings and load as floats).
    Args:
        - tree: a loaded YAML value
        - where: its location, for the message
    """
    if isinstance(tree, str) and _NUMBER.match(tree.strip()):
        if tree.strip().lstrip("+-").lower() in ("inf", "nan"):
            raise ValueError(f"{where}: {tree!r} was read as a string; write YAML's .inf")
        raise ValueError(f"{where}: {tree!r} was read as a string; write it as a float with a decimal point and a "
                         f"signed exponent, e.g. 1.0e-3")
    if isinstance(tree, Mapping):
        for k, v in tree.items():
            _refuse_numeric_strings(v, f"{where}.{k}")
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            _refuse_numeric_strings(v, f"{where}[{i}]")


def load_yaml(path: Path) -> dict:
    """
    Reads one YAML file strictly.
    Args:
        - path: the file
    Returns:
        - its top-level mapping
    """
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        tree = yaml.load(f, Loader=_StrictLoader)
    if not isinstance(tree, dict):
        raise ValueError(f"{path}: the top level must be a mapping")
    _refuse_numeric_strings(tree, str(path))
    return tree


class Reader:
    """
    Takes the keys of one YAML mapping, each exactly once and with its type checked, and refuses what is left over.
    """

    def __init__(self, mapping: Mapping, where: str):
        """
        Args:
            - mapping: the YAML mapping
            - where: its location (file and key path), for messages
        """
        if not isinstance(mapping, Mapping):
            raise ValueError(f"{where}: expected a mapping, got {type(mapping).__name__}")
        self._mapping = dict(mapping)
        self._taken: set[str] = set()
        self.where = where

    def _take(self, key: str) -> Any:
        if key not in self._mapping:
            raise ValueError(f"{self.where}: missing key {key!r}")
        self._taken.add(key)
        return self._mapping[key]

    def str(self, key: str, choices: tuple[str, ...] | None = None) -> str:
        """
        Returns a string value, optionally one of choices.
        """
        v = self._take(key)
        if not isinstance(v, str):
            raise ValueError(f"{self.where}.{key}: expected a string, got {v!r}")
        if choices is not None and v not in choices:
            raise ValueError(f"{self.where}.{key}: {v!r} is not one of {choices}")
        return v

    def float(self, key: str, positive: bool = False, infinite: bool = False) -> float:
        """
        Returns a float value. An int is refused (floats carry a decimal point), and so are NaN and, unless infinite is
        set, an infinity.
        """
        v = self._take(key)
        if not isinstance(v, float):
            raise ValueError(f"{self.where}.{key}: expected a float with a decimal point, got {v!r}")
        if math.isnan(v) or (math.isinf(v) and not infinite):
            raise ValueError(f"{self.where}.{key}: expected a finite number, got {v!r}")
        if positive and not v > 0.0:
            raise ValueError(f"{self.where}.{key}: must be positive, got {v!r}")
        return v

    def int(self, key: str, minimum: int | None = None) -> int:
        """
        Returns an integer value.
        """
        v = self._take(key)
        if not isinstance(v, int) or isinstance(v, bool):
            raise ValueError(f"{self.where}.{key}: expected an integer, got {v!r}")
        if minimum is not None and v < minimum:
            raise ValueError(f"{self.where}.{key}: must be at least {minimum}, got {v}")
        return v

    def bool(self, key: str) -> bool:
        """
        Returns a boolean value.
        """
        v = self._take(key)
        if not isinstance(v, bool):
            raise ValueError(f"{self.where}.{key}: expected true or false, got {v!r}")
        return v

    def floats(self, key: str, shape: tuple[int, ...] | None = None, positive: bool = False) -> np.ndarray:
        """
        Returns a list of floats as a read-only array, optionally of a given shape.
        """
        v = self._take(key)
        if not isinstance(v, list) or not all(isinstance(x, float) for x in v):
            raise ValueError(f"{self.where}.{key}: expected a list of floats with a decimal point, got {v!r}")
        a = np.asarray(v, dtype=float)
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{self.where}.{key}: expected finite numbers, got {v!r}")
        if shape is not None and a.shape != shape:
            raise ValueError(f"{self.where}.{key}: expected shape {shape}, got {a.shape}")
        if positive and not np.all(a > 0.0):
            raise ValueError(f"{self.where}.{key}: every entry must be positive, got {v!r}")
        a = a.astype(float)
        a.setflags(write=False)
        return a

    def raw(self, key: str) -> Any:
        """
        Returns a value as read, for a key whose type the consumer checks (a run's override of an estimator setting).
        """
        return self._take(key)

    def table(self, key: str, columns: int) -> np.ndarray:
        """
        Returns a list of rows of floats, each with the given number of columns, as a read-only array.
        """
        v = self._take(key)
        if not isinstance(v, list) or not v or not all(
                isinstance(row, list) and len(row) == columns and all(isinstance(x, float) for x in row) for row in v):
            raise ValueError(f"{self.where}.{key}: expected rows of {columns} floats with a decimal point, got {v!r}")
        a = np.array(v, dtype=float)
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{self.where}.{key}: expected finite numbers, got {v!r}")
        a.setflags(write=False)
        return a

    def int_groups(self, key: str) -> tuple[tuple[int, ...], ...]:
        """
        Returns a list of lists of non-negative integers.
        """
        v = self._take(key)
        if not isinstance(v, list) or not all(isinstance(g, list) and all(
                isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in g) for g in v):
            raise ValueError(f"{self.where}.{key}: expected lists of non-negative integers, got {v!r}")
        return tuple(tuple(g) for g in v)

    def strs(self, key: str) -> tuple[str, ...]:
        """
        Returns a list of strings.
        """
        v = self._take(key)
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise ValueError(f"{self.where}.{key}: expected a list of strings, got {v!r}")
        return tuple(v)

    def section(self, key: str) -> "Reader":
        """
        Returns a reader of a nested mapping.
        """
        return Reader(self._take(key), f"{self.where}.{key}")

    def items(self, key: str) -> list["Reader"]:
        """
        Returns readers of a list of mappings.
        """
        v = self._take(key)
        if not isinstance(v, list):
            raise ValueError(f"{self.where}.{key}: expected a list, got {v!r}")
        return [Reader(x, f"{self.where}.{key}[{i}]") for i, x in enumerate(v)]

    def keys(self) -> tuple[str, ...]:
        """
        Returns every key of the mapping, in file order (for name-keyed tables).
        """
        return tuple(self._mapping)

    def done(self) -> None:
        """
        Raises if a key was never taken.
        """
        left = [k for k in self._mapping if k not in self._taken]
        if left:
            raise ValueError(f"{self.where}: unknown key(s) {left}")
