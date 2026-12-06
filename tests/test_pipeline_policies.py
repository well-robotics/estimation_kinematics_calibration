r"""
The shipped stopping policies carry the values their docstrings and CAEKF's settings say: a test of behaviour at a
configured value must follow the file, and a change of these must be seen.
"""

from __future__ import annotations

from legged_estimation.inference.policies import P3, BloeschGN, Converged, Fixed
from legged_estimation.pipeline import load_policy


def test_the_shipped_policies():
    assert load_policy("converged") == Converged(1e-10, 1e-6, 20, True, 1e-3)
    assert load_policy("p3") == P3(0.03, 2, 4, 1e-6, 1e-3)
    assert load_policy("bloesch") == BloeschGN(1e-10, 1e-6, 20, 1e-3, 0.5, 1e-4, 30)
    assert load_policy("one_step") == Fixed(1)
