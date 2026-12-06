r"""
The window solvers by name, each loaded only when asked for: a process holds at most one native back-end (their
libraries share SONAMEs; inference/native/claim.py).
"""

from __future__ import annotations

from collections.abc import Mapping

from legged_estimation.inference.policies import BloeschGN, Converged, Fixed, P3

SOLVERS = ("reference_gn", "fatrop", "acados", "gn")


def solver_and_options(name: str, family: str, policy: Converged | P3 | BloeschGN | Fixed,
                       settings: Mapping | None = None) -> tuple[object, object]:
    """
    Returns a window solver and its options.
    Args:
        - name: the solver's name
        - family: the window's family, bloesch or hartley
        - policy: the stopping policy of a step-by-step solver (inference/policies.py), of the outer loop of Fatrop
          and acados on Hartley's window, and of the kernel
        - settings: the back-end's block of the estimator file (configs/estimators/*.yaml solver), None for the
          reference
    Returns:
        - the solver
        - its options
    """
    if name == "reference_gn":
        from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions

        return ReferenceGN(), ReferenceOptions(policy)
    if name == "fatrop":
        if family == "hartley":
            from legged_estimation.inference.fatrop.hartley import FatropHartley, FatropHartleyOptions

            return FatropHartley(), FatropHartleyOptions(policy)
        from legged_estimation.inference.fatrop.bloesch import FatropBloesch, FatropBloeschOptions

        return FatropBloesch(), FatropBloeschOptions(**settings)
    if name == "acados":
        if family == "hartley":
            from legged_estimation.inference.acados.hartley import AcadosHartley, AcadosHartleyOptions

            return AcadosHartley(), AcadosHartleyOptions(policy)
        from legged_estimation.inference.acados.bloesch import AcadosBloesch, AcadosBloeschOptions

        return AcadosBloesch(), AcadosBloeschOptions(**settings)
    if name == "gn":
        from legged_estimation.inference.gn import GnOptions, GnWindowSolver

        return GnWindowSolver(), GnOptions(policy)
    raise ValueError(f"no window solver {name!r}; one of {SOLVERS}")
