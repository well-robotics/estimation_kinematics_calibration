# Benchmarks & Results

All four estimators (Bloesch OC-EKF, Hartley InEKF, Bloesch OC-MHE, Hartley InMHE), all four MHE solver backends, and the JAX differentiable calibration pipeline are benchmarked end-to-end on real hardware logs from two distinct legged platforms:

- **Unitree B1 (12-DoF Quadruped, 200 Hz)**: A 216 s hardware log (`datasets/b1/`) spanning standing, posture maneuvers, and a 158 s continuous trot with full motion-capture ground truth.
- **Unitree G1 (29-DoF & 23-DoF Humanoid, 500 Hz)**: 48 [BeyondMimic](https://beyondmimic.github.io/) hardware logs — 42 OptiTrack motion-capture takes (27 train / 15 held-out) of dynamic skills plus 6 long truth-free logs (walk, run, side flip, double high kick, taekwondo clips).

## Headline Performance Summary

| Estimator | B1 Trot Vel RMSE | G1 Held-Out Skill RMSE | Python Online p50 (B1 / G1) | C++17 `online_core` G1 p50 / p99 | RT Heap Allocs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hartley InEKF** *(default)* | **4.05 cm/s** | **22.3 cm/s** | 0.59 / 0.47 ms | **0.022 / 0.024 ms** | **0** |
| **Hartley InMHE** *(C++ GN, `p3`)* | **4.05 cm/s** | **22.3 cm/s** | **0.59 / 0.40 ms** | 0.59 / 0.88 ms | **0** |
| **Bloesch OC-EKF** | **4.04 cm/s** | 23.3 cm/s | **0.40 / 0.35 ms** | **0.020 / 0.022 ms** | **0** |
| **Bloesch OC-MHE** *(C++ GN, `p3`)* | 4.07 cm/s | 23.4 cm/s | 0.83 / 0.53 ms | 0.53 / 0.68 ms | **0** |

## Key Empirical Findings

1. **Default on-robot choice (`Hartley InEKF` / `Hartley InMHE`)**: Across both robots, Hartley's $SE_{2+m}(3)$ invariant formulation achieves the best (or within 0.3% of best) velocity accuracy and outperforms Bloesch by ~4.6–5.1% on highly dynamic G1 humanoid skills, well inside both the 5 ms (B1) and 2 ms (G1) control cycles.
2. **Exact solver parity**: Across every B1 and G1 log, the C++17 zero-allocation kernel, reference NumPy GN, Fatrop, and acados produce **identical estimates to three significant digits** (each window within $10^{-3}\sigma$ of reference), and the bounded real-time `p3` policy (2–4 steps) matches `converged` verbatim.
3. **Differentiable auto-calibration wins from catastrophic starts**: Trust-region LM rescues the severely mis-tuned `trust_imu` start on B1 from **152.6 → 4.59 cm/s** (beating the 4.71 cm/s hand-tuned baseline), lowers held-out G1 skill velocity error by **30% (Hartley) and 60% (Bloesch)**, and restores velocity NEES from $> 100$ down to `1.6–1.8`.
4. **Zero-shot GMO transfer via load shares**: Expressing GMO thresholds as dimensionless shares of the startup standing load eliminates all 22/48 startup refusals at G1's toe contact point with zero robot-specific force tuning.

::::{grid} 1 3 3 3
:gutter: 3

:::{grid-item-card} Unitree B1 (Quadruped)
:link: b1
:link-type: doc

216 s hardware trot, 22-run estimator/solver/tuning matrix, latency benchmarks, and trajectory/error/NEES plots.
:::

:::{grid-item-card} Unitree G1 (Humanoid)
:link: g1
:link-type: doc

18-config contact-point & GMO ablation, 29-DoF vs. 23-DoF parity across 42 mocap takes, and truth-free walk/run drifts.
:::

:::{grid-item-card} Calibration Results (B1 & G1)
:link: calibration
:link-type: doc

Bad-start rescue, EKF vs. MHE IFT gradient cosine alignment, L-BFGS-B failure analysis, and G1 cross-robot calibration.
:::
::::

```{toctree}
:maxdepth: 2

b1
g1
calibration
```
