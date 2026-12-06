r"""
What the tests read from the shipped configuration rather than repeat: a test of behaviour at the configured value must
follow the file.
"""

from __future__ import annotations

from legged_estimation.config import load_yaml
from legged_estimation.paths import CONFIGS

RECENTRE_RADIUS_M = load_yaml(CONFIGS / "estimators" / "hartley_inekf.yaml")["recentre_radius_m"]
