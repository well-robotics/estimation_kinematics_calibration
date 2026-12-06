"""
L3: inference and solvers. Kalman updates, the reference Gauss-Newton (chain QR) and the three window back-ends (the
custom C++ Gauss-Newton, Fatrop, acados), each a separate native module loaded on demand, one per process. Nothing here
imports a native module at package import.
"""
