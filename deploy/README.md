# Deployment (`deploy/`)

Real-time C++17 and ROS 2 Jazzy (`ros2_control` / `legged_control2` / BeyondMimic `motion_tracking_controller`) deployment packages for `legged_estimation`.

All deployment code lives strictly under `deploy/`, leaving the Python research library (`src/legged_estimation/`) and the Eigen-only Gauss-Newton core (`cpp/`) untouched.

---

## Architecture

```text
deploy/
├── online_core/                         # Pure C++17 online library (ZERO ROS dependencies)
│   ├── include/legged/online/           #   config, contact_kinematics, torque_frontend,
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

### Supported Estimators

All five estimators share the same `legged_estimation_controllers/StateEstimator` ROS 2 plugin and switch via one YAML line (`state_estimator.ros__parameters.estimator.type`):

| `estimator.type` | Backend | Model / Notes | G1 29-DoF Step Time (p50 / p99, GCC 13 `-O3`) | RT Heap Allocs |
| :--- | :--- | :--- | :---: | :---: |
| `hartley_inmhe` | `legged::hartley::Kernel` (`cpp/`) | Contact-aided Right-Invariant MHE (`N=10`) | `0.59 ms / 0.88 ms` | `0` |
| `bloesch_mhe` | `legged::bloesch::Kernel` (`cpp/`) | Observability-constrained Bloesch MHE (`N=10`) | `0.53 ms / 0.68 ms` | `0` |
| `hartley_inekf` | `legged::online::HartleyInEkf` | Contact-aided Right-Invariant EKF | `0.022 ms / 0.024 ms` | `0` |
| `bloesch_ekf` | `legged::online::BloeschEkf` | Observability-constrained Bloesch EKF | `0.020 ms / 0.022 ms` | `0` |
| `lkf` | `LkfAdapter` | Baseline `legged_control2` v3.6 GMO + Linear Kalman Filter | — | — |

### Key Engineering Invariants

1. **Single Source of Truth**: `legged_online_core` directly reads `robots/<robot>/robot.yaml`, `robots/<robot>/estimation.yaml`, and `configs/estimators/policies.yaml` — no duplicated noise or armature tables in ROS YAML files.
2. **Zero Steady-State Heap Allocations**: Verified over 5,000+ ticks on both Unitree B1 (12-DoF, 4 contacts) and Unitree G1 (29-DoF, 2 contacts) under `LD_PRELOAD=liblegged_malloc_count.so`.
3. **Exact IMU-to-Root Frame Bridge (`FrameBridge`)**: Internal estimation runs in IMU frame $B$ (`imu_in_pelvis` + optional `mounting_rpy_rad`); `FrameBridge` transforms pose and local twist back to `LeggedModel`'s root frame $P$ (`pelvis` / `trunk`) with exact lever-arm compensation ($v_P = R_{PB} R_{WB}^\top v_{WB} - \omega_P \times p_{PB}$) and locks a one-time ground height offset $p_{\text{ground}}$ at the end of the still window so the robot stands on $z = 0$ in RViz and `StandbyController`.
4. **Shared `LeggedModel` Isolation & ABI Safety**: Links against official `ros-jazzy-legged-model` without mutating its `pinocchio::Model` (rebasing, armature, and toe contact offsets remain private inside `legged_online_core`), exports a new pluginlib class `legged_estimation_controllers/StateEstimator`, and never shadows official `liblegged_estimation.so`.
5. **`-fno-fast-math` Guard**: `legged_control2` passes a 64-bit `LeggedModel::SharedPtr*` through `hardware_interface::StateInterface`'s `double` slot (subnormal IEEE-754 exponent). `legged_estimation_controllers` enforces `-fno-fast-math` in CMake and fails to compile if `__FAST_MATH__` is defined.

---

## Build & Verify

### 1. Standalone C++17 Build (No ROS Required)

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

To run differential numerical parity tests against Python `OnlineEstimator`:

```bash
python deploy/online_core/tests/export_reference.py --dataset b1 --steps 4200 --out /tmp/ref_b1.bin
LD_PRELOAD=/tmp/legged_online_build/liblegged_malloc_count.so \
  /tmp/legged_online_build/test_online_core \
    --repo-root "$(pwd)" --trace /tmp/ref_b1.bin --bench-steps 0 --require-zero-alloc
```

### 2. ROS 2 Jazzy `colcon` Build (with `legged_control2`)

From a ROS 2 Jazzy environment containing `ros-jazzy-legged-model` and `ros-jazzy-legged-controllers`:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths deploy \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
source install/setup.bash
colcon test --base-paths deploy --event-handlers console_direct+
colcon test-result --all --verbose
```

For cross-compilation to an onboard ARM64 (`aarch64`) compute unit (e.g., Unitree G1 / Jetson Orin), keep `-DLEGGED_NATIVE_ARCH=OFF` (the default in `deploy/online_core`) so `-march=native` is omitted.

---

## Using with `legged_control2` / BeyondMimic

1. Source your built workspace overlay (`source install/setup.bash`) on top of `/opt/ros/jazzy/setup.bash`.
2. In your robot's `controllers.yaml` (see templates in [`deploy/ros2/legged_estimation_controllers/config/g1/controllers.yaml`](ros2/legged_estimation_controllers/config/g1/controllers.yaml) and [`config/b1/controllers.yaml`](ros2/legged_estimation_controllers/config/b1/controllers.yaml)):
   - Keep the controller instance name strictly **`state_estimator`** (downstream `StandbyController`, `OnnxController`, and `MotionTrackingController` claim the `state_estimator/legged_model` state interface).
   - Set `state_estimator.type: legged_estimation_controllers/StateEstimator`.
   - Point `estimator.robot_config`, `estimator.estimation_config`, and (optionally) `estimator.policies_config` to your checkout's `robots/<robot>/` and `configs/estimators/policies.yaml`.
   - Choose `estimator.type`: `hartley_inmhe`, `hartley_inekf`, `bloesch_mhe`, `bloesch_ekf`, or `lkf`.

### ROS 2 Topics & Services

| Interface | Type | Description |
| :--- | :--- | :--- |
| `state_estimator/legged_model` | `StateInterface` (`double`) | Exported `LeggedModel::SharedPtr*` for downstream controllers |
| `/tf` | `tf2_msgs/msg/TFMessage` | `odom -> <base_name>` transform |
| `/joint_states` | `sensor_msgs/msg/JointState` | Joint positions, velocities, efforts |
| `~/odom` | `nav_msgs/msg/Odometry` | Root pose and local twist |
| `~/contact_wrenches/<contact>` | `geometry_msgs/msg/WrenchStamped` | Estimated world-frame contact wrench per foot |
| `~/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | Ready/buffering/refused status, biases, solver iterations, step ms, contact probabilities |
| `~/reset_estimator` | `std_srvs/srv/Trigger` | Lock-free atomic reset back into the startup still window |

### Hardware & MuJoCo Startup Checklist (Hoist -> Ground -> Still Window)

Proprioceptive estimators (`hartley_*`, `bloesch_*`) initialize roll/pitch, gyro bias, accelerometer scale, and per-foot contact load thresholds (`load_shares`) from the robot's startup still window (`robot.yaml` `startup.still_s`, default `2.0 s`):

1. **Before lowering onto the ground (on hoist)**: `StandbyController` can activate immediately — while `state_estimator` is buffering (or refusing start because feet are unloaded), `FrameBridge` populates `LeggedModel` with a safe kinematic standby pose (`z` from FK, `v = 0`).
2. **Lower the robot onto flat ground in double/quadruple support** and hold still for `2.0 s`.
3. If the robot moved during the initial window, either wait for the automatic retry window or call:
   ```bash
   ros2 service call /state_estimator/reset_estimator std_srvs/srv/Trigger {}
   ```
4. Check `~/diagnostics` (`ready: true`, `level: OK`) before switching from `standby_controller` to `walking_controller` / `motion_tracking_controller`.
