"""
Hartley's model (docs/contact_aided_ekf.md, docs/contact_aided_mhe.md): the state on SE_{2+m}(3) with only the contacts
in stance, in the order they were added, and a left increment (state.py), the one-step model, its exact transition and
noise (process.py), the kinematic measurement (measurement.py), and the same as CasADi residuals (symbolic.py).
"""
