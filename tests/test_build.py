"""
The native module _gn is built from the current C++ tree.
"""

from __future__ import annotations

import pytest

from legged_estimation import provenance

pytestmark = pytest.mark.gn


def test_gn_module_is_built_from_this_tree():
    from legged_estimation.inference import _gn

    info = _gn.build_info()
    assert set(info) >= {"cpp_digest", "native_target_sha256", "march", "flags", "cxx_flags", "compile_environment",
                         "compiler", "nanobind", "eigen", "cplusplus", "max_contacts", "max_steps"}
    assert info["cpp_digest"] == provenance.cpp_tree_digest(), "cpp/ changed since _gn was built: pip install -e ."
    assert info["cplusplus"] == 201703
    if "-march=native" in info["flags"] and info["native_target_sha256"]:
        assert info["march"]
    on_disk = provenance.native_build()["gn"]
    assert {k: info[k] for k in on_disk} == on_disk, "_gn_build_info.json describes another build"


def test_the_target_it_was_built_for_is_read_in_a_fixed_width():
    """
    GCC wraps the list of what -march=native resolves to at the terminal's width, and the module holds its digest.
    """
    from legged_estimation.inference import _gn
    from legged_estimation.inference.native.toolchain import toolchain_identity

    built = _gn.build_info()["native_target_sha256"]
    if built:
        assert built == toolchain_identity()["target_sha256"]


def test_the_python_knows_the_kernels_limit_on_a_policy():
    from legged_estimation.inference import _gn
    from legged_estimation.inference.gn import MAX_STEPS

    assert MAX_STEPS == _gn.build_info()["max_steps"]

