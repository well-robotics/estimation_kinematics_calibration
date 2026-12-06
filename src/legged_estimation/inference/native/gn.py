r"""
Loads the custom kernel's module, once for a process: a window at a time comes through here, and reading what is mapped
costs more than solving one. The process is claimed first, what it maps is read before and after the load (one back-end
per process), and the module must be built from this tree of cpp/.
"""

from __future__ import annotations

from functools import lru_cache
from types import ModuleType

from legged_estimation.digests import cpp_tree_digest
from legged_estimation.inference.native.claim import CLAIMED, claim, release
from legged_estimation.inference.native.guard import check_mapped
from legged_estimation.paths import has_source_tree


@lru_cache(maxsize=1)
def load_gn() -> ModuleType:
    """
    Returns the module.
    Raises:
        - RuntimeError: another back-end holds the process, or cpp/ changed since the module was built
    """
    fresh = not CLAIMED
    claim("gn")
    try:
        check_mapped("gn")
        from legged_estimation.inference import _gn

        check_mapped("gn")
        if has_source_tree():
            built, tree = _gn.build_info()["cpp_digest"], cpp_tree_digest()
            if built != tree:
                raise RuntimeError(f"_gn was built from another tree of cpp/ ({built[:12]}, this one {tree[:12]}): "
                                   "pip install --no-build-isolation --no-deps -e .")
    except BaseException:
        if fresh:
            release("gn")
        raise
    return _gn
