# legged_estimation

[![CI](https://github.com/well-robotics/estimation_kinematics_calibration/actions/workflows/ci.yml/badge.svg)](https://github.com/well-robotics/estimation_kinematics_calibration/actions/workflows/ci.yml)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2510.11539-b31b1b.svg)](https://arxiv.org/abs/2510.11539)
[![Docs](https://img.shields.io/badge/Docs-Math%20%26%20Benchmarks-0e8a6d.svg)](https://denglinc.github.io/legged_estimation/)
[![C++17 Kernel](https://img.shields.io/badge/C%2B%2B17%20GN%20Kernel-0%20Heap%20Allocs-ff7f0e.svg)](cpp/)

Proprioceptive state estimation (**OC-EKF, InEKF, OC-MHE, InMHE**) and **bi-level differentiable calibration** for legged robots — using only an IMU, joint encoders, and joint torques (no camera, LiDAR, or foot-force sensors).

| Unitree B1 (Quadruped, 200 Hz) | Unitree G1 (29-DoF Humanoid, 500 Hz) |
| :---: | :---: |
| ![Unitree B1 Demo](docs/figures/readme/b1_mujoco_demo_readme.gif) | ![Unitree G1 Demo](docs/figures/readme/g1_mujoco_demo_readme.gif) |

*`Hartley InMHE` estimate (**orange**) vs. motion-capture truth (**cyan**), with ground trajectories and torque-only GMO stance forces (**green**).*

## Highlights

- **Unified EKF → MHE Estimation**: Implements **Bloesch OC-EKF / OC-MHE** and **Hartley $\mathrm{SE}_{2+m}(3)$ InEKF / InMHE** with a causal torque-only Generalized Momentum Observer (GMO) contact front end.
- **Bi-Level Differentiable Calibration**: Automatically tunes IMU, contact-slip, and kinematic noise covariances in float64 JAX via gauge-free trust-region Levenberg–Marquardt (EKF forward-mode AD & MHE Implicit Function Theorem) plus exact 1D NEES scaling.
- **Real-Time Embedded Deployment**: Standalone zero-heap-allocation C++17 library (`deploy/online_core/`, `0.02 ms` EKF / `0.59 ms` MHE at 500 Hz) and drop-in ROS 2 Jazzy `legged_control2` plugin (`deploy/ros2/`).

## Paper-to-Code Map (`arXiv:2510.11539`)

| Paper Component | Where to Find It |
| :--- | :--- |
| Unified OC-EKF / InEKF / OC-MHE / InMHE + torque-only GMO (Sec. III) | `main` (`src/legged_estimation/`, `cpp/`) |
| Multi-scale TR-LM + EKF AD / MHE IFT + NEES scaling on B1 & G1 (Sec. IV–V) | `main` (`src/legged_estimation/differentiable/`, `scripts/train.py`) |
| Standalone C++17 (`0`-alloc) & ROS 2 Jazzy deployment (Sec. IV–V) | `main` (`deploy/online_core/`, `deploy/ros2/`) |
| Dense-SPD Frank–Wolfe & joint four-foot / base-to-marker offsets (STRIDE & B1) | Tag [`v1.0-paper`](https://github.com/well-robotics/estimation_kinematics_calibration/tree/v1.0-paper) |

## Repository Layout

```text
legged_estimation/
├── src/legged_estimation/   # Python library: Lie groups, Bloesch & Hartley models, EKF/MHE, JAX twins
├── cpp/                     # Eigen-only zero-allocation C++17 Chain-QR Gauss-Newton MHE kernel
├── deploy/                  # Standalone C++17 online stack (online_core/) & ROS 2 Jazzy plugin (ros2/)
├── configs/ & robots/       # Estimator configs, policies, Unitree B1 & G1 URDFs and calibrated noise
├── datasets/b1/             # Bundled 216 s Unitree B1 hardware log + motion capture (via Git LFS)
├── scripts/                 # CLI entrypoints: run.py, train.py, check.py, frontend.py, report.py
└── docs/                    # Sphinx documentation site (https://denglinc.github.io/legged_estimation/)
```

---

## Install

Tested on **Linux x86-64** with a C++17 compiler (`g++`/`clang++`) and `mamba`/`conda`. The 216 s **Unitree B1** hardware dataset is bundled via Git LFS; **Unitree G1** logs come from [BeyondMimic](https://beyondmimic.github.io/) and can be imported locally via `scripts/import_takes.py`.

```bash
git clone https://github.com/well-robotics/estimation_kinematics_calibration.git
cd estimation_kinematics_calibration
git lfs install --local && git lfs pull              # fetch bundled Unitree B1 dataset

mamba env create -f environment.yml && conda activate legged
pip install --no-build-isolation --no-deps -e .      # Python package + C++17 GN kernel

# Optional: JAX CPU (float64) for differentiable calibration (scripts/train.py)
pip install --no-deps jax==0.12.0.1 jaxlib==0.12.0.1 ml_dtypes==0.6.0 opt_einsum==3.4.0

# Verify installation (fast unit tests + C++17 kernel)
python scripts/check.py --only core,gn
```

---

## Quickstart

### 1. Reproduce the Bundled Unitree B1 Benchmark (Works Out of the Box)

```bash
python scripts/run.py b1_hartley_inekf b1_hartley_inmhe_gn b1_bloesch_ekf b1_bloesch_mhe_gn --jobs 4
```

### 2. Python Online API

`OnlineEstimator` wraps the torque-only GMO contact detector, startup still-window initializer (`2 s` standing still to estimate tilt, gyro bias, and standing load), and any estimator behind one causal `step()` call:

```python
from legged_estimation import OnlineEstimator, Reading

# Default per robots/g1_29dof/robot.yaml: hartley_inekf
# Or select MHE on the C++17 kernel: OnlineEstimator("g1_29dof", "hartley_inmhe", solver="gn")
estimator = OnlineEstimator("g1_29dof")

# Inputs: t [s], q [rad], qd [rad/s], tau [N*m] in robot.yaml joint order;
#         acc [m/s^2] & gyro [rad/s] in body/IMU frame B; optional controller cycle counter.
estimate = estimator.step(Reading(t, q, qd, tau, acc, gyro, cycle=k))  # None during startup still window
if estimate is not None:
    p_wb, v_wb, R_wb = estimate.x.p, estimate.x.v, estimate.x.R_WB
```

### 3. Auto-Calibrate Noise Covariances (JAX, Bundled Unitree B1)

```bash
# Fast EKF forward-mode AD route (~1-11 min on 5 CPU cores); rescues catastrophic trust_imu start
python scripts/train.py fit --family hartley --start trust_imu

# Direct MHE Implicit Function Theorem (IFT) route (~3-6 h on CPU)
python scripts/train.py fit-mhe --family hartley --start pretuning

# Score train & held-out splits and apply Stage-2 NEES covariance scaling
# (<fit_dir> is printed at the end of fit/fit-mhe under results/training/)
python scripts/train.py evaluate <fit_dir>
```

### 4. Deploy (Standalone C++17 or ROS 2 Jazzy)

- **Standalone C++17** (`deploy/online_core/`, requires Eigen 3.4+, Pinocchio 3/4+, `yaml-cpp`; zero ROS dependencies, `0` steady-state heap allocations):
  ```bash
  cmake -S deploy/online_core -B build/online -DCMAKE_BUILD_TYPE=Release
  cmake --build build/online -j$(nproc) && ctest --test-dir build/online --output-on-failure
  ```
- **ROS 2 Jazzy (`legged_control2` drop-in plugin)** (`deploy/ros2/`):
  ```bash
  source /opt/ros/jazzy/setup.bash
  colcon build --base-paths deploy --cmake-args -DCMAKE_BUILD_TYPE=Release
  ```
  Switch between `hartley_inmhe`, `hartley_inekf`, `bloesch_mhe`, `bloesch_ekf`, and `lkf` with one YAML line; `policy_name: "p3"` selects the bounded real-time Gauss–Newton policy (2–4 iterations per window). Full C++ API, `controllers.yaml` templates, and hardware startup checklist are in [deploy/README.md](deploy/README.md).

<details>
<summary><strong>Minimal C++17 &amp; ROS 2 Usage Snippets</strong></summary>

```cpp
#include "legged/online/config.hpp"
#include "legged/online/online_estimator.hpp"

auto rcfg = legged::online::load_robot_config("robots/g1_29dof/robot.yaml");
auto ecfg = legged::online::load_estimation_config(
    "robots/g1_29dof/estimation.yaml", legged::online::ModelFamily::kHartley, "calibrated");
legged::online::EstimatorOptions opts;
opts.kind = legged::online::EstimatorKind::kHartleyInMhe;
opts.horizon = 10;
legged::online::OnlineEstimator estimator(rcfg, ecfg, opts);

if (estimator.step({t, q, qd, tau, acc, gyro, cycle}) == legged::online::StepStatus::kReady) {
  const auto& est = estimator.latest();  // p, v, R_WB, b_w, b_a, contact
}
```

```yaml
# controllers.yaml (see deploy/ros2/legged_estimation_controllers/config/{g1,b1}/controllers.yaml)
state_estimator:
  ros__parameters:
    model: {base_name: "pelvis", six_dof_contact_names: ["LL_FOOT", "LR_FOOT"]}
    estimator:
      type: "hartley_inmhe"   # hartley_inmhe | hartley_inekf | bloesch_mhe | bloesch_ekf | lkf
      robot_config: "/path/to/legged_estimation/robots/g1_29dof/robot.yaml"
      estimation_config: "/path/to/legged_estimation/robots/g1_29dof/estimation.yaml"
      policies_config: "/path/to/legged_estimation/configs/estimators/policies.yaml"
      policy_name: "p3"       # bounded real-time GN policy (2-4 steps/window)
```

</details>

---

## Benchmarks

Real-hardware evaluation on **Unitree B1** (216 s, 200 Hz trot) and **Unitree G1** (48 logs, 500 Hz [BeyondMimic](https://beyondmimic.github.io/) dynamic skills). Full ablations, solver comparisons (`C++17 GN`, `acados`, `Fatrop`), and derivations are on the [documentation site](https://denglinc.github.io/legged_estimation/).

| Estimator | B1 Trot Vel RMSE | G1 Held-Out Skill RMSE | G1 Vel NEES | B1 MHE Solve p50 | C++17 G1 Step p50 / p99 | RT Heap Allocs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hartley InEKF** *(default)* | **4.05 cm/s** | **22.3 cm/s** (`-30%`) | **1.6** | — | **0.022 / 0.024 ms** | **0** |
| **Hartley InMHE** *(C++ GN, `p3`)* | **4.05 cm/s** | **22.3 cm/s** (`-30%`) | **1.6** | **0.40 ms** | 0.59 / 0.88 ms | **0** |
| **Bloesch OC-EKF** | **4.04 cm/s** | 23.3 cm/s (`-60%`) | 1.8 | — | **0.020 / 0.022 ms** | **0** |
| **Bloesch OC-MHE** *(C++ GN, `p3`)* | 4.07 cm/s | 23.4 cm/s (`-60%`) | 1.8 | 0.81 ms | 0.53 / 0.68 ms | **0** |

*Auto-calibration rescues the catastrophic `trust_imu` start on B1 from `152.6 → 4.59 cm/s` (beating the `4.71 cm/s` hand-tuned baseline), cuts held-out G1 dynamic skill velocity RMSE by **30%–60%**, and restores overconfident velocity NEES from **97–133** down to **1.6–1.8**.*

![Bad-Start Rescue on Unseen Held-Out Trot](docs/figures/readme/calibration_bad_start.png)

![Unitree B1 Held-Out Trot Tracking](docs/figures/readme/b1_tracking_ekf_mhe.png)

![Unitree G1 29-DoF Held-Out Dynamic Skill vs OptiTrack](docs/figures/readme/g1_tracking_optitrack.png)

<details>
<summary><strong>More Figures: Calibration Convergence (Nominal &amp; Bad Start), EKF–MHE Equivalence &amp; Contact Observer</strong></summary>

<br>

| Nominal Start (`pretuning`) | Degraded Start (`trust_imu`) |
| :---: | :---: |
| ![Calibration Loss from Nominal Start](docs/figures/readme/calibration_loss_pretuning.png) | ![Calibration Loss from Degraded Start](docs/figures/readme/calibration_loss_trust_imu.png) |

![Full 216 s Consistency and EKF-MHE Equivalence](docs/figures/readme/b1_ekf_vs_mhe.png)

![Torque-Only Contact Front End vs Motion Capture](docs/figures/readme/b1_contact_frontend.png)

</details>

---

## Documentation, Citation & License

- **Documentation**: [Docs Home](https://denglinc.github.io/legged_estimation/) · [Contact GMO](https://denglinc.github.io/legged_estimation/source/foundations/contact_gmo.html) · [EKF](https://denglinc.github.io/legged_estimation/source/ekf/index.html) · [MHE & Solvers](https://denglinc.github.io/legged_estimation/source/mhe/index.html) · [Calibration](https://denglinc.github.io/legged_estimation/source/calibration/index.html) · [Results (B1 & G1)](https://denglinc.github.io/legged_estimation/source/results/index.html) · [Deploy Guide](https://denglinc.github.io/legged_estimation/source/deployment.html)

```bibtex
@inproceedings{cheng2026legged_bilevel_calibration,
  title         = {Simultaneous Calibration of Noise Covariance and Kinematics for State Estimation of Legged Robots via Bi-level Optimization},
  author        = {Denglin Cheng and Jiarong Kang and Xiaobin Xiong},
  booktitle     = {Proceedings of the IEEE International Conference on Robotics and Automation (ICRA)},
  year          = {2026},
  pages         = {2441--2448},
  doi           = {10.1109/ICRA57385.2026.11697412},
  eprint        = {2510.11539},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO}
}
```

Released under the [BSD-3-Clause](LICENSE) license. See [THIRD_PARTY.md](THIRD_PARTY.md) for bundled robot descriptions and benchmark acknowledgements.
