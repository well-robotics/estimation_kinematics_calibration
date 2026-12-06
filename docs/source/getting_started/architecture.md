# System Architecture

`legged_estimation` is organized as a strictly layered estimation, optimization, calibration, and deployment stack. Every architectural boundary is enforced automatically by `tests/test_architecture.py`.

## Estimation Pipeline Overview

All estimators consume the exact same causal sensor stream and contact front-end output:

```text
  IMU (acc, gyro) + Joint Encoders (q, qd) + Joint Torques (tau)
                             │
                             ▼
        ┌────────────────────────────────────────────┐
        │   Startup Still Window & Preprocessing     │  acc scale s_a, initial roll/pitch,
        │   (data/preprocessing.py / StillInit C++)  │  initial gyro bias b_w0, stale mask
        └────────────────────┬───────────────────────┘
                             │
                             ▼
        ┌────────────────────────────────────────────┐
        │    Torque-Only Contact Front End (GMO)     │  Generalized Momentum Observer (Pinocchio)
        │    (data/frontend.py / TorqueFrontend C++) │  → normal force n_i, flags C_i, prob p_i,
        └────────────────────┬───────────────────────┘    slip scale s_{i,k} = 1 / (min p + ε)
                             │
             ┌───────────────┴───────────────┐
             ▼                               ▼
   ┌─────────────────────┐         ┌──────────────────────┐
   │  Single-Step Filter │         │ Sliding-Window MHE   │
   │  • Bloesch OC-EKF   │  N = 0  │ • Bloesch MHE        │
   │  • Hartley InEKF    │ ◄─────► │ • Hartley InMHE      │
   └─────────────────────┘  exact  └──────────┬───────────┘
                                              │
                     ┌────────────────────────┼────────────────────────┐
                     ▼                        ▼                        ▼
             C++17 GN Kernel          Reference GN (NumPy)      Fatrop / acados
             (0 heap allocs)          (Chain QR benchmark)      (Form B OCP / SQP)
```

For offline noise calibration, the JAX differentiable layer (`src/legged_estimation/differentiable/`) mirrors both the EKF filters (forward-mode AD) and the sliding-window MHEs (Implicit Function Theorem) to bit-level parity and optimizes log-variances directly against motion-capture velocity and tilt errors.

## Strict Layer Hierarchy

Inside `src/legged_estimation/`, imports point strictly downward along the core dependency stack:

```text
  evaluation / pipeline / online          (experiment orchestration, scoring, live loop)
           │
           ├──► estimators                (bloesch_ekf, hartley_inekf, bloesch_mhe, hartley_inmhe, moving_horizon)
           │         │
           │         ├──► inference       (kalman, gn, reference_gn, policies, native C++ _gn, fatrop, acados)
           │         │         │
           │         │         └──► problems  (bloesch/hartley factors, arrival cost, chain QR elimination, whitening)
           │         │                   │
           │         └───────────────────┴──► models  (sensors, bloesch/{state,process,measurement}, hartley/...)
           │                                     │
           │                                     └──► lie  (so3, sek3, symbolic Lie algebra for CasADi)
           │
           ├──► differentiable            (JAX float64 twins: EKF, MHE, IFT, trust-region LM, multi-take vmap)
           └──► robot / data / simulation (Pinocchio URDF kinematics & dynamics, GMO front end, dataset adapters)
```

### Enforced Repository Invariants

1. **Robot-agnostic core**: Neither the five core layers (`lie`, `models`, `problems`, `inference`, `estimators`) nor `differentiable`, `robot`, `pipeline`, or `evaluation/metrics.py` contain any robot name, joint name, or link name. All robot-specific definitions live strictly in `robots/<robot>/robot.yaml` and `robots/<robot>/estimation.yaml`.
2. **Zero file I/O in core layers**: Core estimation modules operate purely on arrays and dataclasses (except `inference/native` build cache management).
3. **Zero finite differences in estimators or calibration**: Every analytical Jacobian is verified against CasADi/Pinocchio automatic differentiation or exact Lie-group identities. Finite differences appear only inside `tests/differentiable/` as an independent numerical check of the JAX AD/IFT gradients.
4. **Single native solver per process**: Because acados ships its own `libblasfeo` and CasADi's Fatrop plugin links conda's `libblasfeo`, `scripts/check.py` and `scripts/run.py` isolate native backends into separate worker processes.
5. **Single source of truth for deployment**: `deploy/online_core/` reads `robots/<robot>/robot.yaml`, `robots/<robot>/estimation.yaml`, and `configs/estimators/policies.yaml` directly — no duplicated parameter tables in C++ or ROS YAML files.

## Repository Layout

| Directory | Role |
| :--- | :--- |
| `src/legged_estimation/` | Core Python research library (Lie groups, models, factors, solvers, estimators, JAX calibration) |
| `cpp/` | Eigen-only, zero-heap-allocation C++17 MHE Gauss–Newton kernel (`legged_gn`) + `nanobind` bindings |
| `deploy/online_core/` | Standalone C++17 online estimation library (GMO front end + StillInitializer + EKF/MHE, zero ROS) |
| `deploy/ros2/` | ROS 2 Jazzy `legged_control2` `ChainableControllerInterface` plugin and `FrameBridge` adapter |
| `robots/` | Robot URDFs, contact points, IMU timing/mounting, GMO armature, and calibrated noise YAML files |
| `configs/` | Estimator configs, stopping policies (`policies.yaml`), benchmark run matrix (`runs.yaml`), G1 take splits |
| `datasets/` | Bundled Unitree B1 hardware dataset (`b1.zarr`, CSV, URDF) and dataset specs |
| `scripts/` | CLI entry points: `run.py`, `train.py`, `frontend.py`, `report.py`, `check.py`, `import_bag.py` |
| `docs/` | Sphinx Book Theme documentation (this site) |

## Adding a New Robot

Because the core layers are completely robot-free, integrating a new quadruped or humanoid requires **zero core code changes**:

1. **Create `robots/<name>/robot.yaml`**: Specify the URDF path and SHA-256, `imu_frame` (must be fixed to the root body for the InEKF and GMO), sensor-order `joint_names`, `contacts` (frame + optional offset), IMU `lag_s` / `hold` rule, GMO `armature_kgm2`, `clock.dt_s`, and `startup.still_s`.
2. **Identify rotor armature** (if absent from URDF): Run `python scripts/frontend.py armature --dataset <dataset>` to fit reflected rotor inertia per kinematic depth directly on swing phases without motion capture (see {doc}`../foundations/contact_gmo`).
3. **Create `robots/<name>/estimation.yaml`**: Initialize from B1's calibrated densities (or run `python scripts/train.py fit` / `fit-takes` if motion capture is available) and define the diagonal initial prior `prior`.
4. **Verify**: Run `OnlineEstimator("<name>")` in Python or point `deploy/online_core/` / `controllers.yaml` directly to your new YAML files.
