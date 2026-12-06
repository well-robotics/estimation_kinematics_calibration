"""
Contact-aided state estimation for legged robots: the Bloesch and Hartley models, their EKFs and MHEs, and the solvers
of the MHE windows.

The names below are this package's interface (README.md, The interface), each imported on first use, so that
`import legged_estimation` loads nothing heavy:

    robots and runs           load_robot, load_robot_settings, load_estimation, OnlineEstimator, Reading, Estimate,
                              make_estimator, ContactFrontend, fit_armature, load_recording, load_run, run_config, score
    analytic Jacobians        bloesch_F (the observability-constrained F at its linearization point), bloesch_Q,
                              bloesch_H; hartley_transition (Phi by the Psi series with Van Loan's Q^L), hartley_psi,
                              hartley_H; so3, sek3 (Exp, Log, Jl, Jr, Ad)
    the windows' stages       window_stages (CasADi Functions, for code generation elsewhere)
"""

from __future__ import annotations

import importlib

# public name -> (module, attribute; None for the module itself)
_EXPORTS = {
    "load_robot": ("legged_estimation.robot.description", "load_robot"),
    "load_robot_settings": ("legged_estimation.data.dataset", "load_robot_settings"),
    "load_estimation": ("legged_estimation.data.dataset", "load_estimation"),
    "OnlineEstimator": ("legged_estimation.online", "OnlineEstimator"),
    "Reading": ("legged_estimation.online", "Reading"),
    "Estimate": ("legged_estimation.online", "Estimate"),
    "make_estimator": ("legged_estimation.pipeline", "make_estimator"),
    "ContactFrontend": ("legged_estimation.data.frontend", "ContactFrontend"),
    "fit_armature": ("legged_estimation.data.frontend", "fit_armature"),
    "load_recording": ("legged_estimation.pipeline", "load_recording"),
    "load_run": ("legged_estimation.pipeline", "load_run"),
    "run_config": ("legged_estimation.pipeline", "run_config"),
    "score": ("legged_estimation.pipeline", "score"),
    "bloesch_F": ("legged_estimation.models.bloesch.process", "F_constrained"),
    "bloesch_Q": ("legged_estimation.models.bloesch.process", "Q_body"),
    "bloesch_H": ("legged_estimation.models.bloesch.measurement", "H_matrix"),
    "hartley_transition": ("legged_estimation.models.hartley.process", "world_transition"),
    "hartley_psi": ("legged_estimation.models.hartley.process", "psi"),
    "hartley_H": ("legged_estimation.models.hartley.measurement", "measurement_jacobian"),
    "so3": ("legged_estimation.lie.so3", None),
    "sek3": ("legged_estimation.lie.sek3", None),
    "window_stages": ("legged_estimation.problems.symbolic", "stages"),
}
__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> object:
    """
    Imports an exported name on first use.
    """
    if name not in _EXPORTS:
        raise AttributeError(f"module 'legged_estimation' has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = importlib.import_module(module)
    value = value if attribute is None else getattr(value, attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
