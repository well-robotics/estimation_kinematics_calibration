# Quickstart

Choose your entry point below: real-time Python inference, offline benchmark reproduction, JAX noise calibration, or embedded C++17 / ROS 2 deployment.

## 1. Python Online Estimator

`OnlineEstimator` wraps the torque-only GMO contact front end, startup still-window initializer, and any of the four estimators behind a single causal `step()` interface:

```python
from legged_estimation import OnlineEstimator, Reading

# Default per robots/g1_29dof/robot.yaml: hartley_inekf
estimator = OnlineEstimator("g1_29dof")

# Or switch to sliding-window Hartley InMHE on the C++17 zero-alloc GN kernel:
estimator_mhe = OnlineEstimator("g1_29dof", estimator="hartley_inmhe", solver="gn")

# Feed sensor packets sample by sample (returns None during startup still window)
estimate = estimator.step(Reading(t, q, qd, tau, acc, gyro, cycle=k))
if estimate is not None:
    p_wb, v_wb, R_wb = estimate.x.p, estimate.x.v, estimate.x.R_WB
    b_w, b_a = estimate.x.b_w, estimate.x.b_a
```

:::{note}
During the initial `startup.still_s` (default `2.0 s`), `OnlineEstimator.step()` buffers readings, runs the GMO contact front end to measure the standing load $L$, computes accelerometer scale $s_a$, roll/pitch tilt, and initial gyroscope bias $\hat{\mathbf{b}}_{\omega,0}$, and checks startup refusal criteria. It returns `None` until the robot passes the still-window check.
:::

## 2. Run Offline Benchmarks

Reproduce any entry of the benchmark matrix in `configs/runs.yaml` via `scripts/run.py`:

```bash
# List available run configurations
python scripts/run.py --list 'b1_*'

# Run B1 filters and MHE (C++ GN kernel)
python scripts/run.py b1_hartley_inekf b1_bloesch_ekf b1_hartley_inmhe_gn b1_bloesch_mhe_gn --jobs 4

# Regenerate documentation tables and figures from results/runs/
python scripts/report.py b1
```

## 3. Auto-Calibrate Noise Covariances (JAX)

Calibrate IMU, contact-slip, and kinematic noise densities automatically from motion capture using trust-region Levenberg–Marquardt (`scripts/train.py`):

```bash
# Fast calibration through the differentiable EKF twin (~1–11 min on 5 CPU workers)
python scripts/train.py fit --family hartley --start trust_imu

# Direct calibration through the differentiable MHE twin via Implicit Function Theorem
python scripts/train.py fit-mhe --family hartley --start pretuning

# Evaluate calibrated noise (automatically applies NEES covariance scaling)
python scripts/train.py evaluate <fit_result_dir>

# Multi-take calibration across 27 Unitree G1 mocap takes
python scripts/train.py fit-takes --family hartley
```

See {doc}`../calibration/index` for the complete mathematical derivation and {doc}`../calibration/optimization` for full CLI options.

## 4. Deploy in C++17 or ROS 2 Jazzy

::::{tab-set}

:::{tab-item} Standalone C++17 (`deploy/online_core/`)
Zero ROS dependencies, zero steady-state heap allocations:

```cpp
#include "legged/online/config.hpp"
#include "legged/online/online_estimator.hpp"

auto rcfg = legged::online::load_robot_config("robots/g1_29dof/robot.yaml");
auto ecfg = legged::online::load_estimation_config(
    "robots/g1_29dof/estimation.yaml",
    legged::online::ModelFamily::kHartley,
    "calibrated");

legged::online::EstimatorOptions opts;
opts.kind = legged::online::EstimatorKind::kHartleyInMhe;
opts.horizon = 10;
legged::online::OnlineEstimator estimator(rcfg, ecfg, opts);

if (estimator.step({t, q, qd, tau, acc, gyro, cycle}) == legged::online::StepStatus::kReady) {
  const auto& est = estimator.latest();  // p, v, R_WB, b_w, b_a, contact
}
```
:::

:::{tab-item} ROS 2 Jazzy (`legged_control2` plugin)
Build the overlay and switch estimator backends with a single YAML line:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths deploy --cmake-args -DCMAKE_BUILD_TYPE=Release
```

```yaml
# controllers.yaml
controller_manager:
  ros__parameters:
    update_rate: 500
    state_estimator:
      type: legged_estimation_controllers/StateEstimator

state_estimator:
  ros__parameters:
    model: {base_name: "pelvis", six_dof_contact_names: ["LL_FOOT", "LR_FOOT"]}
    estimator:
      type: "hartley_inmhe"   # hartley_inmhe | hartley_inekf | bloesch_mhe | bloesch_ekf | lkf
      robot_config: "/path/to/legged_estimation/robots/g1_29dof/robot.yaml"
      estimation_config: "/path/to/legged_estimation/robots/g1_29dof/estimation.yaml"
      policies_config: "/path/to/legged_estimation/configs/estimators/policies.yaml"
      policy_name: "p3"
```
:::
::::

See {doc}`../deployment` for full build commands, `FrameBridge` kinematics, and the hardware hoist-to-ground startup checklist.
