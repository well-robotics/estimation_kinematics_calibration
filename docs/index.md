# Welcome to legged_estimation!

Real-time proprioceptive state estimation (**EKF & MHE**) and **JAX differentiable noise calibration** for legged robots — using only an IMU and joint encoders/torques, with no camera, LiDAR, terrain map, or foot-force sensor.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Unitree B1 (Quadruped, 200 Hz)
:text-align: center

![Unitree B1 MuJoCo Demo](/figures/readme/b1_mujoco_demo_readme.gif)
:::

:::{grid-item-card} Unitree G1 (29-DoF Humanoid, 500 Hz)
:text-align: center

![Unitree G1 MuJoCo Demo](/figures/readme/g1_mujoco_demo_readme.gif)
:::
::::

*`Hartley InMHE` estimate (**orange**) vs. motion-capture truth (**cyan**), with ground trajectories and torque-only GMO stance forces (**green**).*

## Key Capabilities

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Torque-Only Contact Front End (GMO)
:link: source/foundations/contact_gmo
:link-type: doc

Causal, estimation-independent **Generalized Momentum Observer** in Pinocchio with load-normalized hysteresis, logistic contact probabilities, probabilistic slip scaling, and self-supervised rotor-armature fitting.
:::

:::{grid-item-card} Unified EKF → MHE Estimation
:link: source/ekf/index
:link-type: doc

**Bloesch OC-EKF** and **Hartley $\mathrm{SE}_{2+m}(3)$ InEKF**, each lifted to sliding-window MHE (**OC-MHE** & **InMHE**) with exact $N = 0$ equivalence identities and a zero-heap-allocation **C++17 Gauss–Newton kernel** (`< 0.6 ms/step` at 500 Hz).
:::

:::{grid-item-card} Differentiable Auto-Calibration (JAX)
:link: source/calibration/index
:link-type: doc

Bi-level calibration of IMU, slip, and kinematic noise covariances via trust-region Levenberg–Marquardt through float64 **EKF forward-mode AD** and **MHE Implicit Function Theorem** twins, plus NEES scale calibration.
:::

:::{grid-item-card} Hardware & ROS 2 Deployment
:link: source/deployment
:link-type: doc

Run in Python (`OnlineEstimator`), standalone zero-allocation C++17 (`deploy/online_core/`), or as a drop-in **ROS 2 Jazzy `legged_control2`** `StateEstimator` plugin (`deploy/ros2/`).
:::
::::

:::{note}
**Paper-to-Code Map (`arXiv:2510.11539`)**: The `main` branch hosts the unified OC-EKF / InEKF / OC-MHE / InMHE stack, torque-only GMO contact front end, JAX trust-region LM / IFT / NEES calibration (Unitree B1 & G1), and C++17 / ROS 2 deployment. The original dense-SPD Frank–Wolfe & joint four-foot / base-to-marker kinematic offset calibration prototype (STRIDE & B1) is archived at tag [`v1.0-paper`](https://github.com/denglinc/legged_estimation/tree/v1.0-paper).
:::

```{toctree}
:maxdepth: 1
:caption: Getting Started

source/getting_started/installation
source/getting_started/quickstart
source/getting_started/architecture
```

```{toctree}
:maxdepth: 1
:caption: Foundations

source/foundations/mathematical_preliminaries
source/foundations/contact_gmo
```

```{toctree}
:maxdepth: 2
:caption: State Estimation

source/ekf/index
source/mhe/index
```

```{toctree}
:maxdepth: 2
:caption: Calibration

source/calibration/index
```

```{toctree}
:maxdepth: 2
:caption: Benchmarks & Results

source/results/index
```

```{toctree}
:maxdepth: 1
:caption: Deployment & Reference

source/deployment
source/reference/config_cli
source/reference/papers
```

## License & Citation

`legged_estimation` is released under the [BSD-3-Clause License](https://github.com/denglinc/legged_estimation/blob/main/LICENSE). See [THIRD_PARTY.md](https://github.com/denglinc/legged_estimation/blob/main/THIRD_PARTY.md) for bundled robot descriptions and benchmark acknowledgements.

If you use `legged_estimation` in your research, please cite:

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
