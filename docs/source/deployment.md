# C++17 & ROS 2 Jazzy Deployment

`deploy/` provides real-time **standalone C++17** (`deploy/online_core/`) and **ROS 2 Jazzy** (`ros2_control` / `legged_control2` / BeyondMimic `motion_tracking_controller`) deployment packages, strictly separated from the Python research library (`src/legged_estimation/`) and the Eigen-only Gauss–Newton core (`cpp/`).

---

## 1. Deployment Architecture

```text
deploy/
├── online_core/                         # Pure C++17 online library (ZERO ROS dependencies)
│   ├── include/legged/online/           #   config, contact_kinematics, torque_frontend (GMO),
│   │                                    #   still_initializer, hartley_inekf, bloesch_ekf,
│   │                                    #   online_estimator
│   ├── src/
│   └── tests/                           #   export_reference.py + test_online_core (0-alloc + diff)
└── ros2/
    ├── legged_estimation_adapters/      # ROS-free C++17 ament package (ZERO rclcpp)
    │                                    #   StateEstimatorBase, FrameBridge, LkfAdapter,
    │                                    #   LeggedEstimatorAdapter
    └── legged_estimation_controllers/   # ROS 2 Jazzy ChainableControllerInterface plugin
        ├── legged_estimation_controllers.xml
        ├── config/{g1,b1}/controllers.yaml
        ├── include/ & src/              #   StateEstimatorController (pluginlib, -fno-fast-math)
        └── tests/test_plugin_harness.cpp
```

### Supported Estimators & C++17 Latencies

All five estimators share one `legged_estimation_controllers/StateEstimator` ROS 2 plugin and switch via a single YAML line (`state_estimator.ros__parameters.estimator.type`):

| `estimator.type` | Backend | Model / Notes | G1 29-DoF Step Time (p50 / p99, GCC 13 `-O3`) | RT Heap Allocs |
| :--- | :--- | :--- | :---: | :---: |
| `hartley_inmhe` | `legged::hartley::Kernel` (`cpp/`) | Contact-aided Right-Invariant MHE ($N = 10$) | `0.59 ms / 0.88 ms` | **0** |
| `bloesch_mhe` | `legged::bloesch::Kernel` (`cpp/`) | Observability-constrained Bloesch MHE ($N = 10$) | `0.53 ms / 0.68 ms` | **0** |
| `hartley_inekf` | `legged::online::HartleyInEkf` | Contact-aided Right-Invariant EKF | `0.022 ms / 0.024 ms` | **0** |
| `bloesch_ekf` | `legged::online::BloeschEkf` | Observability-constrained Bloesch EKF | `0.020 ms / 0.022 ms` | **0** |
| `lkf` | `LkfAdapter` | Baseline `legged_control2` v3.6 GMO + Linear Kalman Filter | — | — |

### Key Engineering Invariants

1. **Single Source of Truth**: `legged_online_core` loads `robots/<robot>/robot.yaml`, `robots/<robot>/estimation.yaml`, and `configs/estimators/policies.yaml` directly — zero duplicated noise or armature tables in ROS configs.
2. **Zero Steady-State Heap Allocations**: Verified over 5,000+ steps on both Unitree B1 (12-DoF, 4 contacts) and Unitree G1 (29-DoF, 2 contacts) under `LD_PRELOAD=liblegged_malloc_count.so`.
3. **Exact IMU-to-Root `FrameBridge`**: Internal estimation runs strictly in IMU frame $\mathcal B$ (`imu_in_pelvis` + optional `mounting_rpy_rad`). `FrameBridge` transforms pose and local twist back to `LeggedModel`'s root frame $\mathcal P$ (`pelvis` / `trunk`) with exact lever-arm velocity compensation:

   $$
   \mathbf v_{\mathcal P} = \mathbf R_{\mathcal P\mathcal B}\,\mathbf R_{\mathcal W\mathcal B}^\top \mathbf v_{\mathcal W\mathcal B} - \boldsymbol\omega_{\mathcal P} \times \mathbf p_{\mathcal P\mathcal B},
   $$

   and locks a one-time ground height offset $p_{\mathrm{ground}}$ at the end of the still window so the robot stands at $z = 0$ in RViz and `StandbyController`.
4. **ABI & `LeggedModel` Isolation**: Links against official `ros-jazzy-legged-model` without mutating its `pinocchio::Model` (rebasing, armature, and toe contact offsets stay private inside `legged_online_core`), exports `legged_estimation_controllers/StateEstimator`, and never shadows official `liblegged_estimation.so`.
5. **`-fno-fast-math` Guard**: `legged_control2` passes a 64-bit `LeggedModel::SharedPtr*` through `hardware_interface::StateInterface`'s `double` slot (subnormal IEEE-754 exponent). `legged_estimation_controllers` enforces `-fno-fast-math` in CMake and fails to compile if `__FAST_MATH__` is defined.

---

## 2. Build & Verification

:::::{tab-set}

::::{tab-item} Standalone C++17 (Zero ROS)
Requires Eigen 3.4+, Pinocchio 3/4+, and `yaml-cpp`:

```bash
cmake -S deploy/online_core -B /tmp/legged_online_build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/legged_online_build -j$(nproc)
ctest --test-dir /tmp/legged_online_build --output-on-failure

# 5,000-step zero-allocation + latency verification
LD_PRELOAD=/tmp/legged_online_build/liblegged_malloc_count.so \
  /tmp/legged_online_build/test_online_core \
    --repo-root "$(pwd)" --bench-steps 5000 --require-zero-alloc
```

Differential numerical parity test against Python `OnlineEstimator`:

```bash
python deploy/online_core/tests/export_reference.py --dataset b1 --steps 4200 --out /tmp/ref_b1.bin
LD_PRELOAD=/tmp/legged_online_build/liblegged_malloc_count.so \
  /tmp/legged_online_build/test_online_core \
    --repo-root "$(pwd)" --trace /tmp/ref_b1.bin --bench-steps 0 --require-zero-alloc
```
::::

::::{tab-item} ROS 2 Jazzy (`colcon`)
In a ROS 2 Jazzy workspace with `ros-jazzy-legged-model` and `ros-jazzy-legged-controllers`:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths deploy \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
source install/setup.bash
colcon test --base-paths deploy --event-handlers console_direct+
colcon test-result --all --verbose
```

:::{tip}
When cross-compiling for onboard ARM64 (`aarch64`, e.g., Unitree G1 / Jetson Orin), keep `-DLEGGED_NATIVE_ARCH=OFF` (the default in `deploy/online_core`) so `-march=native` is omitted.
:::
::::
:::::

---

## 3. ROS 2 `legged_control2` / BeyondMimic Integration

1. Source your workspace overlay (`source install/setup.bash`) on top of `/opt/ros/jazzy/setup.bash`.
2. Configure `controllers.yaml` (see templates in `deploy/ros2/legged_estimation_controllers/config/{g1,b1}/controllers.yaml`):
   - Keep the controller instance name strictly **`state_estimator`** (downstream `StandbyController`, `OnnxController`, and `MotionTrackingController` claim `state_estimator/legged_model`).
   - Set `state_estimator.type: legged_estimation_controllers/StateEstimator`.
   - Point `estimator.robot_config`, `estimator.estimation_config`, and `estimator.policies_config` to your checkout's `robots/<robot>/` and `configs/estimators/policies.yaml`.

### ROS 2 Interfaces

| Interface | Type | Description |
| :--- | :--- | :--- |
| `state_estimator/legged_model` | `StateInterface` (`double`) | Exported `LeggedModel::SharedPtr*` for downstream controllers |
| `/tf` | `tf2_msgs/msg/TFMessage` | `odom -> <base_name>` transform |
| `/joint_states` | `sensor_msgs/msg/JointState` | Joint positions, velocities, efforts |
| `~/odom` | `nav_msgs/msg/Odometry` | Root pose and local twist |
| `~/contact_wrenches/<contact>` | `geometry_msgs/msg/WrenchStamped` | Estimated world-frame contact wrench per foot |
| `~/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | Ready/buffering/refused status, biases, solver iterations, step ms, contact probabilities |
| `~/reset_estimator` | `std_srvs/srv/Trigger` | Lock-free atomic reset back into the startup still window |

---

## 4. Hardware & MuJoCo Startup Checklist (Hoist → Ground → Still Window)

1. **On the hoist (before lowering)**: `StandbyController` can activate immediately — while `state_estimator` is buffering or refusing start due to unloaded feet, `FrameBridge` populates `LeggedModel` with a safe kinematic standby pose ($z$ from FK, $\mathbf v = \mathbf 0$).
2. **Lower onto flat ground** in double/quadruple support and hold motionless for `startup.still_s` (default `2.0 s`).
3. **If disturbed during startup**, either wait for the automatic retry window or reset explicitly:
   ```bash
   ros2 service call /state_estimator/reset_estimator std_srvs/srv/Trigger {}
   ```
4. **Verify readiness** on `~/diagnostics` (`ready: true`, `level: OK`) before switching from `standby_controller` to `walking_controller` or `motion_tracking_controller`.
