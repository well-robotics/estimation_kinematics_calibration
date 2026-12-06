r"""
The differentiable back-end: what the filters and the moving horizon estimators compute, written again in JAX so that
an estimate can be differentiated with respect to the log-variances of the noise (docs/calibration.md, Two routes to
one loss; The MHE's derivative).

    lie             SO(3) and SE_k(3), with values and derivatives finite and exact at zero angle
    params          the noise parameters: log-variances, and the variances the models read
    steps           a log's inputs as arrays of fixed shapes, every decision the data make taken beforehand
    kalman          Cholesky Kalman gain and Joseph covariance update
    hartley_model   Hartley's invariant model and process noise in JAX
    hartley_inekf   Hartley's invariant EKF twin
    bloesch_model   Bloesch's model and process noise in JAX
    bloesch_ekf     Bloesch's EKF twin
    window          band chain QR, Gauss-Newton solver and implicit differentiation
    hartley_window  Hartley's MHE window in JAX
    bloesch_window  Bloesch's MHE window in JAX
    mhe             moving-horizon twins over a whole run, unrolled or implicit
    loss            velocity/tilt loss, gauge basis and NEES scale
    takes           batched multi-take filter evaluation
    optimize        trust-region Levenberg-Marquardt
    parallel        column-split forward-mode Jacobian worker pools

Every array is in double precision: importing the package turns JAX's x64 mode on. Its values are tested against the
numpy implementation, which stays the reference; it is used by no estimator of the pipeline.
"""

import jax

jax.config.update("jax_enable_x64", True)
