r"""
The build cache of the generated back-ends: a key computed before anything is written, a hit that writes nothing, and a
miss built in a private directory and renamed into place, so that processes started together cannot see a half-built
entry. BUILD.json holds the sum of every file of the entry, and a hit reads them again: an entry rewritten in place, as
acados's template does when it is let, is refused and not served.

    build/cache/<backend>/<key>/      the library, the generated sources, BUILD.json (what it links, each file's sum)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

from legged_estimation.paths import BUILD

class BuildFailed(RuntimeError):
    """
    A cache entry could not be built.
    """


def _files(directory: Path) -> dict[str, str]:
    """
    Returns the sum of every file of an entry but BUILD.json, by its path in the entry.
    """
    return {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*")) if p.is_file() and p.name != "BUILD.json"}


def _check_entry(target: Path) -> None:
    """
    Raises:
        - BuildFailed: an entry whose record cannot be read, was made under another key, or whose files are not what its
          build left
    """
    try:
        record = json.loads((target / "BUILD.json").read_text())
    except (OSError, ValueError) as failure:
        raise BuildFailed(f"{target}/BUILD.json cannot be read: delete the entry: it is built again") from failure
    if not isinstance(record, dict) or not isinstance(record.get("files"), dict):
        raise BuildFailed(f"{target} holds no sums of its files: delete it: it is built again")
    if record.get("key") != target.name:
        raise BuildFailed(f"{target} was built under the key {record.get('key')}: delete it: it is built again")
    recorded = record["files"]
    found = _files(target)
    for name in sorted(set(recorded) ^ set(found)):
        raise BuildFailed(f"{target}/{name} is not what the build left: delete the entry: it is built again")
    for name, digest in recorded.items():
        if found[name] != digest:
            raise BuildFailed(f"{target}/{name} changed after its build: delete the entry: it is built again")


def entry(backend: str, key: str, build: Callable[[Path], dict]) -> Path:
    """
    Returns the directory of a cache entry, building it on a miss.
    Args:
        - backend: its back-end
        - key: the digest of what the build depends on (build.py says what it covers)
        - build: makes the entry in the directory it is given; returns what BUILD.json records
    Returns:
        - the directory
    Raises:
        - BuildFailed: the build failed, or an entry is not what its build left
    """
    target = BUILD / "cache" / backend / key
    if (target / "BUILD.json").exists():
        _check_entry(target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=target.parent))
    try:
        record = build(tmp)
        (tmp / "BUILD.json").write_text(json.dumps({"key": key, **record, "files": _files(tmp)}, indent=1,
                                                   sort_keys=True))
        try:
            os.rename(tmp, target)
        except OSError:  # another process got there first, with the same build
            if not (target / "BUILD.json").exists():
                raise
            _check_entry(target)
    except (OSError, ValueError, subprocess.SubprocessError) as failure:
        raise BuildFailed(f"the {backend} build {key[:12]} failed: {failure}") from failure
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return target
