# Configuration & CLI Reference

Every robot model, noise parameter set, solver policy, and benchmark experiment in `legged_estimation` is driven declaratively by YAML files (validated strictly by `src/legged_estimation/config.py`).

:::{note}
**YAML 1.1 float formatting rule.**
All scientific-notation floats in `robots/*/estimation.yaml` must include a decimal point and signed exponent (e.g., `1.0e-03`, not `1e-3`). YAML 1.1 parses `1e-3` as a string, which `config.py` explicitly rejects.
:::

---

## 1. Robot Configuration (`robots/<robot>/robot.yaml`)

Each robot folder holds its URDF, SHA-256 digest, sensor ordering, contact points, IMU timing, and GMO front-end settings:

| Section / Key | Description | Example (Unitree G1 29-DoF) |
| :--- | :--- | :--- |
| `urdf`, `urdf_sha256` | Relative URDF path and verified SHA-256 hash | `urdf/g1/main.urdf` |
| `imu_frame` | URDF link defining body frame $\mathcal B$ (fixed to root body) | `imu_in_pelvis` |
| `joint_names` | Sensor-order joint list (mapped by name to Pinocchio tree) | 29 joints (left leg, right leg, waist, arms) |
| `contacts` | Contact list (`name`, `kind: point`, `frame`, `offset_frame`, `offset_m`) | `LL_FOOT` + `[0.08, 0, 0]` (toe) |
| `imu.lag_s`, `imu.hold` | IMU delay behind joint clock & ZOH rule (`nearest_to_midpoint` or `interval_start`) | `0.0`, `interval_start` |
| `imu.accel_scale`, `imu.mounting_rpy_rad` | Specific-force scaling (`still_window`) and unit mounting rotation | `still_window`, `[0, 0, 0]` |
| `frontend.gain_per_s` | GMO low-pass observer gain $K$ ($\mathrm{s}^{-1}$) | `75.0` |
| `frontend.armature_kgm2` | Reflected rotor inertia per joint ($\mathrm{kg\cdot m^2}$) | Hardware gear ratios or `fit_armature` |
| `frontend.normal` | Normal force axis (`specific_force_low_passed`, `specific_force`, or `body_z`) | `specific_force_low_passed` |
| `frontend.load_shares` | Dimensionless ratios of still load $L$: `enter`, `leave`, `probability_center`, `probability_scale` | `0.596, 0.298, 0.893, 0.0893` |
| `frontend.enter_after_s`, `probability_floor` | Stance entry debounce duration and slip-scale floor $\epsilon$ | `0.002` (2 samples), `0.001` |
| `clock.dt_s`, `startup.still_s` | Nominal cycle period and startup still-window duration | `0.002` (500 Hz), `2.0` s |
| `online.estimator`, `online.solver` | Default backend for `OnlineEstimator("<robot>")` | `hartley_inekf`, `none` |

---

## 2. Noise & Prior Configuration (`robots/<robot>/estimation.yaml`)

- **`noise.hartley` / `noise.bloesch`**: Calibrated continuous-time IMU densities (`sigma2_a`, `sigma2_w`, `sigma2_ba`, `sigma2_bw`), foot-slip densities (`stance`, `swing`), and per-sample kinematic variances (`sigma2_q`, `sigma2_kin`) exported by `scripts/train.py`.
- **`hand_tuned`**: Pre-calibration hand-tuned baseline kept for A/B benchmarking.
- **`prior`**: Initial base & bias standard deviations (`std_position_m`, `std_velocity_mps`, `std_attitude_rad`, `std_bias_acc_mps2`, `std_bias_gyro_radps`) and Bloesch initial foot floor (`foot_variance_m2`, `foot_floor_factor`). Never calibrated.

---

## 3. Stopping Policies (`configs/estimators/policies.yaml`)

Defines named stopping rules shared by Python reference GN, C++17 kernel, and Fatrop/acados outer loops:
- `converged`: `tol=1e-10`, `floor=1e-6`, `max_steps=20`, `first_step_on_failure=true`, `settled=1e-3`.
- `bloesch`: `converged` + Armijo backtracking retreat (`backtrack_floor=1e-3`, `shrink=0.5`, `armijo=1e-4`, `max_halvings=30`).
- `p3`: Real-time bounded policy (`min_steps=2`, `max_steps=4`, `tau=0.03`, `floor=1e-6`, `settled=1e-3`).
- `one_step`: Fixed `k=1` step for exact $N = 0$ filter equivalence checks.

---

## 4. CLI Scripts (`scripts/`)

| Script | Primary Commands | Purpose |
| :--- | :--- | :--- |
| **`scripts/run.py`** | `python scripts/run.py 'b1_*' --jobs 4`<br>`python scripts/run.py --list` | Execute benchmark configurations from `configs/runs.yaml` (process-isolated per native solver) and save trajectories, metrics, and provenance to `results/runs/`. |
| **`scripts/train.py`** | `python scripts/train.py fit --family hartley`<br>`python scripts/train.py fit-mhe --family hartley`<br>`python scripts/train.py fit-takes --family hartley`<br>`python scripts/train.py evaluate <fit_dir>` | Run JAX differentiable calibration (EKF forward-AD, MHE IFT, G1 multi-take), NEES scaling, gradient verification, and YAML export ({doc}`../calibration/optimization`). |
| **`scripts/frontend.py`** | `python scripts/frontend.py forces --dataset b1`<br>`python scripts/frontend.py armature`<br>`python scripts/frontend.py sweep --jobs 20` | Analyze GMO force histograms, fit swing-phase rotor armature without mocap, and run contact-point / threshold / mounting ablations. |
| **`scripts/report.py`** | `python scripts/report.py b1`<br>`python scripts/report.py g1`<br>`python scripts/report.py calibration` | Regenerate benchmark tables (`<!-- report: ... -->`) in `docs/source/results/{b1,g1}.md` and figures in `docs/figures/results_*/`. |
| **`scripts/check.py`** | `python scripts/check.py --only core,gn,fatrop,jax`<br>`python scripts/check.py --slow` | Run pytest groups in isolated processes (preventing `libblasfeo` SONAME conflicts). |
