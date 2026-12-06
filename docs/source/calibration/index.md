# Differentiable Noise Calibration (JAX)

Hand-tuning 11–16 coupled IMU, foot-slip, and kinematic noise covariances across a quadruped or humanoid robot is slow, fragile, and often leaves covariances severely miscalibrated (e.g., velocity NEES $> 100$). `legged_estimation` solves this as a **bi-level optimization problem** {cite}`cheng2026legged_bilevel_calibration`: the inner level runs an exact float64 **JAX twin** of either the Kalman filter or the sliding-window MHE, while the outer level optimizes the log-variances against motion-capture velocity and tilt errors via **trust-region Levenberg–Marquardt**, followed by exact **NEES covariance scaling**.

```text
                       ┌──────────────────────────────────────────────────┐
                       │  Outer Level: Trust-Region Levenberg–Marquardt   │
                       │  Update gauge-free log-variances  φ  (θ = θ₀+Bφ) │
                       └──────────────────┬───────────────▲───────────────┘
                                          │ θ             │ r(φ),  J = ∂r/∂φ
                                          ▼               │
                       ┌──────────────────────────────────┴───────────────┐
                       │  Inner Level: Differentiable JAX Estimator Twin  │
                       │  • EKF Twin  → Forward-Mode AD (jax.jvp + Pool)  │
                       │  • MHE Twin  → Implicit Function Theorem (IFT)   │
                       └──────────────────┬───────────────────────────────┘
                                          │ Estimated trajectory (v̂, R̂)
                                          ▼
                       ┌──────────────────────────────────────────────────┐
                       │  Motion-Capture Loss: Band-Limited Vel + Tilt    │
                       │  L(θ) = ½ mean ‖(e_v/σ_v, e_t/σ_t)‖²            │
                       └──────────────────┬───────────────────────────────┘
                                          │ Converged shape-optimal θ★
                                          ▼
                       ┌──────────────────────────────────────────────────┐
                       │  Post-Hoc Covariance Scale Calibration (NEES)    │
                       │  Bisect log c so mean e_kᵀ(c S_k + Σ_t)⁻¹ e_k = 3│
                       │  Final calibrated noise:  θ_cal = θ★ + log(c)·1  │
                       └──────────────────────────────────────────────────┘
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Differentiating EKF & MHE (AD & IFT)
:link: differentiation
:link-type: doc

Float64 JAX twins, forward-mode `jax.jvp` column sharding, MHE Implicit Function Theorem (matrix-free QR preconditioner), and EKF–MHE gradient alignment.
:::

:::{grid-item-card} Trust-Region LM, Multi-Take & CLI
:link: optimization
:link-type: doc

Exact spectral trust-region solver, why Marquardt scaling & L-BFGS-B fail, zero-$\delta t$ multi-take G1 batching, adoption gates, and `scripts/train.py` CLI guide.
:::
::::

---

## 1. What Is Calibrated: Log-Variance Parameterization

Calibration optimizes the **log-variances** $\boldsymbol\theta = \log\boldsymbol\sigma^2$ (`src/legged_estimation/differentiable/params.py`), matching each estimator family's exact covariance structure:

| Parameter Group | Physical Quantity | Units | Hartley (11 params) | Bloesch (16 params; 13 trained) |
| :--- | :--- | :--- | :--- | :--- |
| **Gyroscope** | $\sigma_\omega^2$ (isotropic density) | $\mathrm{rad^2/s}$ | `sigma2_w` | `sigma2_w` |
| **Accelerometer** | $\boldsymbol\Sigma_a = \operatorname{diag}(\sigma_{a,x}^2, \sigma_{a,y}^2, \sigma_{a,z}^2)$ | $\mathrm{m^2/s^3}$ | `sigma2_a_{x,y,z}` | `sigma2_a_{x,y,z}` |
| **Gyro bias RW** | $\sigma_{b_\omega}^2$ (isotropic density) | $\mathrm{rad^2/s^3}$ | `sigma2_bw` | `sigma2_bw` |
| **Accel bias RW** | $\sigma_{b_a}^2$ (isotropic density) | $\mathrm{m^2/s^5}$ | `sigma2_ba` | `sigma2_ba` |
| **Stance foot slip** | $\sigma_c^2$ (Hartley) / $\boldsymbol\Sigma_c^{\mathrm{st}}$ (Bloesch) | $\mathrm{m^2/s}$ | `slip` *(1 isotropic)* | `stance_{x,y,z}` *(3 diagonal)* |
| **Swing foot slip** | $\boldsymbol\Sigma_c^{\mathrm{sw}}$ (Bloesch only) | $\mathrm{m^2/s}$ | *N/A* | `swing_{x,y,z}` *(held fixed during LM)* |
| **Joint encoders** | $\sigma_{\mathbf q}^2$ (per joint, per sample) | $\mathrm{rad^2}$ | `sigma2_q` | `sigma2_q` |
| **Kinematic model** | $\boldsymbol\Sigma_{\mathrm{kin}}$ (diagonal in $\mathcal B$, per sample) | $\mathrm{m^2}$ | `sigma2_kin_{x,y,z}` | `sigma2_kin_{x,y,z}` |

### Key Structural Properties

1. **Log-space geometry**: Working in $\theta_i = \log \sigma_i^2$ guarantees strictly positive variances ($\sigma_i^2 = e^{\theta_i} > 0$) without inequality constraints, places parameters spanning 15+ orders of magnitude ($10^{-12}$ to $10^3$) in **one dimensionless unit** (a step of $+1$ multiplies any variance by $e$), and automatically applies relative scaling to derivatives: $\partial/\partial\theta_i = \sigma_i^2\,\partial/\partial\sigma_i^2$.
2. **Exact linearity of $\mathbf Q$ and $\mathbf R_y$ in variances**: For fixed IMU readings and biases, every covariance in both models is strictly linear in the variances $\boldsymbol\sigma^2$:

   $$
   \mathbf Q_k(\boldsymbol\theta) = \sum_i e^{\theta_i}\,\mathbf Q_{k,i}, \qquad \mathbf R_{\mathbf y,k}(\boldsymbol\theta) = e^{\theta_q}\,\mathbf J_k\mathbf J_k^\top + \mathbb I \otimes \operatorname{diag}(e^{\boldsymbol\theta_{\mathrm{kin}}}),
   $$

   including Hartley's Van Loan integral (since $\mathbf Q_c$ is linear in $\boldsymbol\sigma^2$ and $\mathbf A^{\mathrm L}$ is independent of $\boldsymbol\theta$). Meanwhile, the discrete dynamics, measurement residuals, GMO contact flags, slip-scale multipliers $s_{i,k}$, and stale-packet rules **do not depend on $\boldsymbol\theta$ at all**.
3. **Held parameters**:
   - **Bloesch swing slip (`swing_{x,y,z}`)**: Held fixed during optimization (`FIXED["bloesch"]`), since it only needs to exceed the swing-velocity bound ({doc}`../ekf/bloesch_ekf`) and the loss is nearly flat along it. It is still scaled uniformly by the post-hoc NEES factor $c$.
   - **Initial prior $\mathbf P_0$**: Never calibrated — $\mathbf P_0$ represents the initial condition after the still window, not a sensor noise parameter.
   - **Bias random walks on short logs**: On 4–27 s Unitree G1 mocap takes, random-walk drifts are unidentifiable; `sigma2_bw` and `sigma2_ba` are held at B1's calibrated values (`TAKES_FIXED`).

---

## 2. Supervision Loss Against Motion Capture

The training objective (`src/legged_estimation/differentiable/loss.py`) reproduces the exact evaluation metrics of `evaluation/metrics.py` inside JAX so that what calibration minimizes is identical to what benchmarks report:

$$
\begin{aligned}
\hat{\mathbf v}^{\mathrm{band}} &= \boldsymbol\kappa \star \int_0^t \hat{\mathbf v}_b(\tau)\,\mathrm d\tau, &
\mathbf e_{v,k} &= ({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k})^\top \hat{\mathbf v}^{\mathrm{band}}_k - {}^{\mathcal B}\mathbf v_{b,k}^{\mathrm{truth}}, \\
\boldsymbol\phi_{W,k} &= \operatorname{Log}\!\Big({}^{\mathcal W}\mathbf R_{\mathcal B_k}^{\mathrm{truth}}\,({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k})^\top\Big), &
\mathbf e_{t,k} &= (\boldsymbol\phi_{W,k})_{xy} - \overline{(\boldsymbol\phi_{W})_{xy}}^{\,\text{first second}}, \\
\mathbf r &= \begin{bmatrix} \mathbf e_v / \sigma_v \\ \mathbf e_t / \sigma_t \end{bmatrix}, &
L(\boldsymbol\theta) &= \frac{1}{2M}\lVert\mathbf r\rVert^2 = \frac{1}{2}\,\overline{\lVert\mathbf r\rVert^2}.
\end{aligned}
$$

### Why Each Term Is Constructed This Way

- **Band-limited velocity matching ($\boldsymbol\kappa \star \int \hat{\mathbf v}\,\mathrm dt$)**: Motion capture measures position and computes ground-truth velocity via a finite-impulse-response derivative kernel $\boldsymbol\kappa$. Integrating the estimator's world velocity via the trapezoid rule and convolving with the **same** derivative kernel $\boldsymbol\kappa$ scores both velocities in the exact same frequency band (dropping half a kernel width at each boundary).
- **Tilt error minus initial misalignment**: $\boldsymbol\phi_W \in \mathbb R^3$ is the world-frame attitude error; only its horizontal roll/pitch components $(\boldsymbol\phi_W)_{xy}$ enter, after subtracting their mean over the run's first `tilt_offset_s` (1.0 s) to remove static mocap-to-IMU mounting offset.
- **Physical noise-floor weighting**: Residuals are normalized by the motion-capture system's own noise standard deviations ($\sigma_v = 7\ \mathrm{mm/s}$, $\sigma_t = 0.1^\circ$), balancing velocity and tilt errors in dimensionless units of what ground truth can resolve.
- **Why position and yaw are excluded**: Both are unobservable ({doc}`../ekf/index`). Their errors execute random walks that no noise tuning can eliminate; including them in $L$ causes the optimizer to overfit covariances to a single log's accidental drift realization.
- **Realistic online initialization & temporal split**: On Unitree B1, every training run starts at the end of the 3 s startup still window (sample 600) — identical to online deployment. The loss supervises the first half of the trot (`[17.405, 100) s`, ~16,500 samples), while the remainder (`[100, 176) s`) is strictly held out.

---

## 3. Scale Invariance, Gauge Projection & Post-Hoc NEES Scaling

A subtle but crucial mathematical invariance governs every Kalman filter and Gaussian MHE:

:::{important}
**Exact Common-Scale Invariance.**
Multiplying every noise covariance ($\mathbf Q_k, \mathbf R_{\mathbf y,k}$) **and** the initial prior $\mathbf P_0$ by any positive scalar $c > 0$ multiplies every predicted covariance $\mathbf P_k^-$ and innovation covariance $\mathbf S_k$ by $c$, leaving every Kalman gain $\mathbf K_k = (c\mathbf P_k^-)\mathbf H_k^\top (c\mathbf S_k)^{-1}$ and every MHE solution $\mathbf x^\star_{s:k}$ **strictly unchanged**. Consequently, the mean-error loss $L(\boldsymbol\theta)$ is completely flat along the common-scale direction $\mathbf 1 = (1, \dots, 1)^\top$!
:::

Because `train_twin` verifies $\mathbf 1^\top \nabla_{\boldsymbol\theta} L + \partial L/\partial \log s_0 = 0$ at initialization (down to machine rounding), optimizing unconstrained $\boldsymbol\theta$ would create a zero singular value in $\mathbf J$ and allow variances to drift arbitrarily in overall scale. `legged_estimation` cleanly decouples **relative noise ratios** from **absolute covariance scale** in two stages:

### Stage 1: Gauge-Orthogonal Subspace Optimization

Let $\mathcal I$ index the $p$ trained log-variances (selected by column matrix $\mathbf E \in \mathbb R^{P\times p}$). We construct an orthonormal basis $\mathbf B \in \mathbb R^{p \times (p-1)}$ spanning the subspace orthogonal to $\mathbf 1_p$ via QR factorization of $[\mathbf 1_p,\ \mathbb I_{p, p-1}]$ (`loss.gauge_basis`), and optimize over $\boldsymbol\phi \in \mathbb R^{p-1}$:

$$
\boldsymbol\theta(\boldsymbol\phi) = \boldsymbol\theta_0 + \mathbf E\,\mathbf B\,\boldsymbol\phi,
\qquad
\mathbf B^\top\mathbf B = \mathbb I_{p-1}, \qquad \mathbf 1_p^\top\mathbf B = \mathbf 0 .
$$

Because $\mathbf B$ has orthonormal columns, Euclidean step lengths in $\boldsymbol\phi$ equal exact Euclidean step lengths in the trained log-variances ($\lVert\Delta\boldsymbol\theta\rVert_2 = \lVert\Delta\boldsymbol\phi\rVert_2$).

### Stage 2: Exact Covariance Calibration by Velocity NEES Bisection

Once trust-region LM finds the optimal relative noise ratios $\boldsymbol\theta^\star$, the overall scale $c > 0$ is fixed so that the filter's reported covariance is **statistically consistent** with its actual errors — meaning the mean **Normalized Estimation Error Squared (NEES)** of the 3D body velocity over the training segment equals its degree of freedom, $d = 3$ (`loss.scale_by_nees`):

$$
f(\log c) = \frac{1}{N_{\mathrm{train}}}\sum_{k \in \text{train}} \mathbf e_{v,k}^\top\big(c\,\mathbf S_k + \boldsymbol\Sigma_{\mathrm{truth}}\big)^{-1}\mathbf e_{v,k} = 3,
$$

where $\boldsymbol\Sigma_{\mathrm{truth}} = \sigma_v^2\mathbb I_3$ and $\mathbf S_k$ is the unscaled ($c = 1$) body-velocity covariance mapped from the estimator's $(v, \theta)$ block:

$$
\mathbf S_k = \mathbf J_{v,k}\,\mathbf P_{v\theta,k}\,\mathbf J_{v,k}^\top, \qquad
\mathbf J_{v,k} = \Big[\,({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k})^\top \quad \big[({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k})^\top\hat{\mathbf v}_{b,k}\big]_\times\,\Big].
$$

Because every term is strictly decreasing in $c > 0$ (and the trajectory errors $\mathbf e_{v,k}$ stay invariant when all covariances scale by $c$), 80 iterations of bisection on $\log c \in [-30, 30]$ locate the unique root to machine precision. The final exported noise shifts every log-variance (including Bloesch's swing slip) uniformly by $\boldsymbol\theta_{\mathrm{cal}} = \boldsymbol\theta^\star + (\log c)\mathbf 1$.

```{toctree}
:maxdepth: 2

differentiation
optimization
```
