"""
Bloesch's model (docs/contact_aided_ekf.md, docs/contact_aided_mhe.md): the state with the contact points in the world
frame and a right attitude error (state.py), the one-step model and its noise (process.py), the kinematic measurement
(measurement.py), and the same as CasADi residuals (symbolic.py). Generic in the number of contacts m, in the robot's
contact order.
"""
