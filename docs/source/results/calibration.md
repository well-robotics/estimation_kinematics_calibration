# Calibration Results (Unitree B1 & Unitree G1)

This page presents full empirical results for differentiable noise calibration ({doc}`../calibration/index`) on both **Unitree B1** (multi-start convergence from severe mis-tunings, EKF vs. MHE IFT comparison, and L-BFGS-B ablation) and **Unitree G1** (multi-take cross-robot calibration across 42 BeyondMimic takes).

---

## 1. Unitree B1: Multi-Start Rescue from Two Bad Starts

Both models (Hartley and Bloesch) are calibrated on B1's training trot `[17.405, 100) s` and evaluated on the unseen held-out trot `[100, 176) s`, through **both** the EKF JAX twin (forward-mode AD) and the MHE JAX twin (Implicit Function Theorem), from two deliberately degraded initializations:

- **`pretuning`** (`11.3 cm/s` training RMSE): Raw rest-window IMU densities (200–900× too small), pre-tuning gyro bias walk & encoder variance, and slip / kinematic noise 10× above tuned values.
- **`trust_imu`** (`97.2 cm/s` training RMSE, `152.6 cm/s` held-out): Extreme mis-tuning that over-trusts the IMU (`sigma2_a = 1e-6`, `sigma2_w = 1e-9`) and distrusts leg kinematics (`slip = 0.1`, `sigma2_kin = 1e-2`).

A calibration route passes acceptance only if it converges from **both** starts to within 2% held-out velocity RMSE of the reference calibration (`LM on EKF from pretuning`). Trust-region LM passes across all four routes; L-BFGS-B fails and is removed.

![Bad-Start Rescue on Unseen Held-Out Trot (152.6 to 4.59 cm/s)](/figures/readme/calibration_bad_start.png)

::::{grid} 1 2 2 2
:gutter: 2

:::{grid-item-card} Nominal Start (`pretuning`)
![Trust-Region LM Loss from Nominal Start](/figures/readme/calibration_loss_pretuning.png)
:::

:::{grid-item-card} Degraded Start (`trust_imu`)
![Trust-Region LM Loss from Degraded Start](/figures/readme/calibration_loss_trust_imu.png)
:::
::::

### Optimization Convergence (All 12 Fits)

| Model | Route | Start | Accepted Steps | Evals | Loss (`start → end`) | Train Vel RMSE (cm/s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Hartley | EKF, LM | `pretuning` | 17 | 19 | `28.87 → 5.17961` | `11.26 → 3.489` |
| Hartley | EKF, LM | `trust_imu` | 29 | 31 | `1933.3 → 5.17968` | `97.25 → 3.488` |
| Bloesch | EKF, LM | `pretuning` | 17 | 18 | `28.86 → 5.13173` | `11.26 → 3.449` |
| Bloesch | EKF, LM | `trust_imu` | 40 | 43 | `1932.8 → 5.13507` | `97.24 → 3.448` |
| Hartley | EKF, L-BFGS-B | `pretuning` | 47 | 54 | `28.87 → 5.22267` | `11.26 → 3.524` |
| Hartley | EKF, L-BFGS-B | `trust_imu` | 17 | 21 | `1933.3 → 7.25977` | `97.25 → 4.125` |
| Bloesch | EKF, L-BFGS-B | `pretuning` | 71 | 79 | `28.86 → 5.13144` | `11.26 → 3.450` |
| Bloesch | EKF, L-BFGS-B | `trust_imu` | 2 | 3 | `1932.8 → 1253.48` | `97.24 → 78.22` |
| Hartley | MHE (IFT), LM | `pretuning` | 17 | 19 | `28.87 → 5.17969` | `11.26 → 3.489` |
| Hartley | MHE (IFT), LM | `trust_imu` | 29 | 31 | `1933.5 → 5.17992` | `97.25 → 3.488` |
| Bloesch | MHE (IFT), LM | `pretuning` | 18 | 20 | `28.86 → 5.15008` | `11.26 → 3.461` |
| Bloesch | MHE (IFT), LM | `trust_imu` | 37 | 39 | `1914.0 → 5.15946` | `97.24 → 3.455` |

*Runtime notes*: EKF LM fits finish in **1–11 min** on 5 CPU workers. MHE IFT fits finish in **2.8–6.0 h** on 1 worker (median `6.4–7.5 min/Jacobian` for Bloesch, `11.5–12.3 min/Jacobian` for Hartley across 19,410 samples, with **0 unsettled windows** across every evaluation). Central differences via the C++ kernel (`2q + 1` parallel rollouts) take 14–45 min and retrace these iterates to every printed digit.

### Held-Out Evaluation Against Hand-Tuned Baseline

| Noise Configuration | Estimator | Train Vel (cm/s) | Held-Out Vel (cm/s) |
| :--- | :--- | :---: | :---: |
| Hand-tuned baseline | Hartley InEKF / InMHE | `3.587 / 3.587` | `4.706 / 4.706` |
| Hand-tuned baseline | Bloesch EKF / MHE | `3.586 / 3.586` | `4.705 / 4.705` |
| **Hartley EKF LM (`pretuning`, exported)** | InEKF / InMHE | **`3.490 / 3.490`** | **`4.590 / 4.589`** |
| Hartley EKF LM (`trust_imu`) | InEKF / InMHE | `3.489 / 3.488` | `4.586 / 4.586` |
| **Bloesch EKF LM (`pretuning`, exported)** | EKF / MHE | **`3.449 / 3.472`** | **`4.603 / 4.637`** |
| Bloesch EKF LM (`trust_imu`) | EKF / MHE | `3.448 / 3.472` | `4.589 / 4.623` |
| Hartley MHE LM (`pretuning`) | InEKF / InMHE | `3.490 / 3.489` | `4.589 / 4.589` |
| Hartley MHE LM (`trust_imu`) | InEKF / InMHE | `3.488 / 3.488` | `4.586 / 4.586` |
| Bloesch MHE LM (`pretuning`) | EKF / MHE | `3.461 / 3.469` | `4.630 / 4.643` |
| Bloesch MHE LM (`trust_imu`) | EKF / MHE | `3.455 / 3.467` | `4.610 / 4.629` |
| Hartley L-BFGS-B (`pretuning`) | InEKF / InMHE | `3.525 / 3.525` | `4.617 / 4.616` *(MHE fails to converge)* |
| Hartley L-BFGS-B (`trust_imu`) | InEKF / InMHE | `4.124 / –` | `5.147 / –` *(crashes at window 0)* |
| Bloesch L-BFGS-B (`pretuning`) | EKF / MHE | `3.450 / 3.473` | `4.607 / 4.640` |
| Bloesch L-BFGS-B (`trust_imu`) | EKF / MHE | `93.78 / 91.69` | `127.4 / 129.5` |

---

## 2. EKF Gradient vs. MHE Gradient Alignment

Direct comparison of $\nabla L_{\mathrm{EKF}}$ (reverse-mode AD) vs. $\nabla L_{\mathrm{MHE}} = \mathbf J^\top \mathbf r / m$ (IFT Jacobian), verified by Richardson central differences on the C++ kernel:

| Model | Evaluation Point | Loss (EKF / MHE) | Cosine Similarity | Max Diff / Max EKF Entry |
| :--- | :--- | :---: | :---: | :---: |
| Hartley | `pretuning` | `28.875 / 28.873` | **0.99999998** | `1.2e-4` |
| Hartley | `trust_imu` | `1933.30 / 1933.46` | **0.99999999** | `4.0e-4` |
| Hartley | EKF calibration optimum | `5.17961 / 5.17999` | **0.9987** | `4.5e-2` |
| Hartley | MHE calibration optimum | `5.17941 / 5.17969` | **0.9990** | `3.4e-2` |
| Bloesch | `pretuning` | `28.862 / 28.859` | **0.9999998** | `5.5e-4` |
| Bloesch | `trust_imu` | `1932.83 / 1913.96` | **0.996** | `0.16` |
| Bloesch | EKF calibration optimum | `5.13173 / 5.16116` | `-0.15` | `3.9` |
| Bloesch | MHE calibration optimum | `5.14226 / 5.15008` | `0.69` | `0.82` |

**Takeaway:** Hartley's invariant EKF and InMHE induce virtually the **same** loss surface — calibrating through the fast EKF twin delivers the MHE optimum directly. Bloesch's gradients match tightly along descent (`pretuning`, `trust_imu`), then separate near their minima (0.2% loss gap) because Bloesch MHE relinearizes its non-invariant model across the horizon while OC-EKF fixes first-estimate points.

---

## 3. Why L-BFGS-B Failed

- **From `trust_imu`**: Unbounded quasi-Newton steps jump by `5`, `21`, and `227` in log-space (Bloesch) or `60–93` along weakly observable directions (Hartley), hitting `NaN`/non-finite losses (`1.1e6`) where scipy's line search aborts at losses `1253` (Bloesch) and `7.26` (Hartley).
- **From `pretuning`**: Although L-BFGS-B lowers the EKF loss on Hartley, it drives weakly identifiable variances to pathological extremes (`sigma2_kin_x = 3e-31 m²`, `sigma2_q = 4e-19 rad²`, `sigma2_bw = 6e-21`), causing **42,598 of 42,600 MHE windows** to hit the 20-iteration cap! Trust-region LM's bounded radius ($\rho \le 2.0$) and spherical damping prevent both failure modes completely.

---

## 4. Unitree G1: Multi-Take Cross-Robot Calibration

Starting from Unitree B1's calibrated noise (with bias random walks held fixed), multi-take LM (`scripts/train.py fit-takes`) calibrates across all 27 G1 training takes simultaneously and evaluates on 15 unseen held-out takes plus truth-free `g1_walk` and `g1_run`:

| Noise | Model | Train Skill (cm/s) | Held-Out Skill (cm/s) | Held-Out Stance (cm/s) | Held-Out Skill NEES | Walk / Run $z$-Drift (cm/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| B1's calibration | Hartley | 36.39 | 31.65 | 0.149 | 97 | `-0.75 / -1.10` |
| **G1 takes fit** | **Hartley** | **26.80** | **22.27 (-30%)** | 0.249 | **1.6** | **`-0.73 / -0.94`** |
| B1's calibration | Bloesch | 58.39 | 58.58 | 0.138 | 133 | `-3.66 / -10.17` |
| **G1 takes fit** | **Bloesch** | **25.79** | **23.29 (-60%)** | 0.238 | **1.8** | **`-0.80 / -1.16`** |

- **Impact**: Cuts held-out dynamic skill error by **30% (Hartley)** and **60% (Bloesch)**, brings velocity NEES from `97–133` down to a consistent `1.6–1.8`, and reduces walking/running height drift. Stance error increases marginally by `1.0 mm/s` (`0.15 → 0.25 cm/s`, near the `0.76 mm/s` OptiTrack standing noise floor), which was explicitly waived (`--waive stance`) to adopt the massive dynamic-skill gains across both 29-DoF and 23-DoF G1 descriptions.

### Exported Calibrated Noise Comparison (`robots/*/estimation.yaml`)

| Parameter | B1 Hartley | B1 Bloesch | G1 Hartley | G1 Bloesch |
| :--- | :--- | :--- | :--- | :--- |
| $\boldsymbol\Sigma_a$ ($\mathrm{m^2/s^3}$) | `[3.27e-4, 1.08e-2, 8.99e-3]` | `[2.06e-4, 9.58e-3, 2.47e-1]` | `[3.68e-2, 7.52e-3, 3.64e-1]` | `[4.23e-2, 3.02e-3, 6.74e-1]` |
| $\sigma_\omega^2$ ($\mathrm{rad^2/s}$) | `5.80e-6` | `3.74e-6` | `2.07e-4` | `1.92e-4` |
| $\sigma_{b_a}^2$ ($\mathrm{m^2/s^5}$) | `4.42e-8` | `2.71e-7` | `2.92e-7` | `1.97e-6` |
| $\sigma_{b_\omega}^2$ ($\mathrm{rad^2/s^3}$) | `5.27e-12` | `4.84e-11` | `3.49e-11` | `3.52e-10` |
| Stance slip ($\mathrm{m^2/s}$) | `6.04e-5` *(iso)* | `[2.09e-5, 4.18e-5, 1.57e-3]` | `4.25e-3` *(iso)* | `[2.81e-3, 8.20e-3, 7.15e-3]` |
| $\sigma_{\mathbf q}^2$ ($\mathrm{rad^2}$) | `1.07e-9` | `1.84e-8` | `3.72e-12` | `5.40e-6` |
| $\boldsymbol\Sigma_{\mathrm{kin}}$ ($\mathrm{m^2}$) | `[8.26e-9, 1.10e-6, 1.58e-10]` | `[1.84e-8, 2.27e-6, 2.81e-8]` | `[5.60e-8, 8.08e-3, 2.77e-12]` | `[1.03e-5, 7.21e-10, 1.49e-9]` |
