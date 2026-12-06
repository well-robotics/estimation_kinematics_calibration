# Moving Horizon Estimation (MHE)

While a Kalman filter updates only the current state, a **moving horizon estimator (MHE)** retains the last $N$ IMU intervals (default $N = 10$, spanning $N + 1$ states $\mathbf x_{s:k} = (\mathbf x_s, \dots, \mathbf x_k)$ with $s = \max(0, k - N)$) and solves jointly over the window as a structured weighted nonlinear least-squares problem.

Both MHE formulations in `legged_estimation` — **Bloesch MHE** and **Hartley $SE_{2+m}(3)$ InMHE** — lift their respective filter models directly onto a sliding chain of states using the exact same sensor models, GMO contact front end, QR marginalization, stopping rules, and four solver backends.

| Property | Bloesch MHE | Hartley InMHE |
| :--- | :--- | :--- |
| **State at $t_j$** | Base pose/velocity, all $m$ contacts, biases ($15 + 3m$, 27D on quadruped) | Base + $m_j$ active stance contacts in $SE_{2+m_j}(3)$, biases ($15 + 3m_j$, 21D in trot) |
| **Increments** | Additive vectors + right body-frame attitude $\delta\boldsymbol\theta \in \mathcal B$ | Left group increment $\boldsymbol\delta \in \mathcal W$ + additive biases $\delta\boldsymbol\theta = (\delta\mathbf b_\omega, \delta\mathbf b_a)$ |
| **Discrete transition** | Attitude frozen at start of step | Exact zero-order hold ($\boldsymbol\Gamma_0, \boldsymbol\Gamma_1, \boldsymbol\Gamma_2$) |
| **Contacts** | Every foot kept in every state; finite large swing density | Foot exists in state only from touchdown to lift-off |
| **Arrival cost** | Exact derivative in **invariant coordinates** separating yaw & position | **First-estimate Jacobian** frozen at anchor $\mathbf W_0\mathbf S_0$ |
| **Nature of estimate** | True minimizer of scalar cost $J(\mathbf x_{s:k})$ | **First-estimate fixed point** $\mathbf A_{\mathrm{FE}}^\top \mathbf e = \mathbf 0$ (no scalar cost) |
| **Gauss–Newton step** | Full steps + Armijo backtracking retreat if step fails to contract | Full steps (no merit function) |

::::{grid} 1 3 3 3
:gutter: 3

:::{grid-item-card} Bloesch MHE
:link: bloesch_mhe
:link-type: doc

True least-squares cost with body-frame transition residuals and invariant-coordinate arrival cost.
:::

:::{grid-item-card} Hartley InMHE
:link: hartley_inmhe
:link-type: doc

$SE_{2+m}(3)$ transition residuals, dynamic contact chains, anchor-Jacobian fixed point, and 30 m working frame.
:::

:::{grid-item-card} Window Solvers & C++17 Kernel
:link: solvers
:link-type: doc

Chain-QR Gauss–Newton (SRIF/RTS), zero-allocation C++17 kernel, stopping policies (`p3`), Fatrop & acados Form B.
:::
::::

---

## 1. Unified Sliding-Window Formulation

### Three Factor Types & Whitening

Three factor families enter every window:

1. **Arrival cost** $\mathbf e^0(\mathbf x_s)$ (already whitened): summarizes every measurement and transition prior to $t_s$.
2. **Transition residuals** $\mathbf e^{\mathrm f}_j(\mathbf x_j, \mathbf x_{j+1})$ for $j = s, \dots, k - 1$, weighted by $\mathbf Q_j^{-1}$ (Bloesch) or $(\mathbf Q^{\mathrm L}_j)^{-1}$ (Hartley).
3. **Kinematic residuals** $\mathbf e^{\mathrm y}_j(\mathbf x_j)$ for every state whose sample measures contacts $\mathcal K_j$, weighted by $\mathbf R_j^{-1}$.

Each residual $\mathbf r$ with covariance $\boldsymbol\Sigma = \mathbf L\mathbf L^\top$ enters **whitened** as $\mathbf e = \mathbf L^{-1}\mathbf r$ (never inverting $\boldsymbol\Sigma$), so $\lVert\mathbf e\rVert^2 = \mathbf r^\top\boldsymbol\Sigma^{-1}\mathbf r$. Stacking all whitened residuals gives $\mathbf e$ and their block-bidiagonal Jacobian $\mathbf A$, yielding the block-tridiagonal Gauss–Newton information matrix $\boldsymbol\Lambda = \mathbf A^\top\mathbf A$ and Gaussian negative log-posterior:

$$
J(\mathbf x_{s:k}) = \tfrac12\big\lVert\mathbf e^0(\mathbf x_s)\big\rVert^2 +
\tfrac12\sum_{j=s}^{k-1}\big\lVert\mathbf e^{\mathrm f}_j(\mathbf x_j, \mathbf x_{j+1})\big\rVert^2_{\mathbf Q_j^{-1}} +
\tfrac12\sum_{j=s}^{k}\big\lVert\mathbf e^{\mathrm y}_j(\mathbf x_j)\big\rVert^2_{\mathbf R_j^{-1}} .
$$

All factor weights are **fixed at factor creation** (each transition's $\mathbf Q$ evaluated once at the solved $\mathbf x_j$; each $\mathbf R_j$ depends only on measured joint angles), avoiding weight-derivative or $\tfrac12\log\det\mathbf Q_j$ bias terms. The online estimate reported at $t_k$ is the newest state $\mathbf x^\star_k$ (older states are smoothed), with Gauss–Newton covariance $\mathbf P_k = [\boldsymbol\Lambda^{-1}]_{kk} = (\mathsf R_{kk}^\top\mathsf R_{kk})^{-1}$.

### The Window Metric ($\sigma$) & Positive Definiteness

Any window increment $\delta\mathbf x_{s:k}$ is measured in the **window's posterior metric**:

$$
n = \lVert\mathbf A\,\delta\mathbf x_{s:k}\rVert = \big(\delta\mathbf x_{s:k}^\top\,\boldsymbol\Lambda\,\delta\mathbf x_{s:k}\big)^{1/2}.
$$

By Cauchy–Schwarz, every linear function $\boldsymbol\ell^\top\delta\mathbf x_{s:k}$ moves by at most $n$ times its posterior standard deviation $(\boldsymbol\ell^\top\boldsymbol\Lambda^{-1}\boldsymbol\ell)^{1/2}$. Thus $n$ is naturally expressed in **posterior standard deviations ($\sigma$)** — used for all stopping thresholds and cross-solver parity tolerances.

Because all continuous noise densities are strictly positive and finite and every step uses the nominal robot cycle $\delta t > 0$, both $\mathbf Q_j$ and $\mathbf Q^{\mathrm L}_j$ are strictly positive definite, and sweeping forward guarantees $\boldsymbol\Lambda \succ 0$ without pinning position or yaw.

---

## 2. Sliding the Window: Arrival Cost & QR Marginalization

### Square-Root vs. Normal Form

The arrival cost is stored in **square-root information form** around a fixed anchor $\mathbf x^{\mathrm a}$:

$$
\mathbf e^0(\mathbf x_s) = \mathbf W_0\,\mathbf S_0\,\boldsymbol\xi_s + \mathbf c_0 ,
\qquad
\tfrac12\lVert\mathbf e^0\rVert^2 = \tfrac12\boldsymbol\xi^\top\mathbf L_0\boldsymbol\xi + \mathbf b_0^\top\boldsymbol\xi + \gamma_0 ,
$$

where $\boldsymbol\xi = \mathbf S_0\boldsymbol\xi_s$ selects coordinates present in the prior (all coordinates in Bloesch; all except newly touching-down feet at $t_s$ in Hartley), $\mathbf L_0 = \mathbf W_0^\top\mathbf W_0$, $\mathbf b_0 = \mathbf W_0^\top\mathbf c_0$, and $\gamma_0 = \tfrac12\lVert\mathbf c_0\rVert^2$. Note that $\mathbf c_0 \neq \mathbf 0$ in general: dropping $\mathbf c_0$ shifts the prior mean back to the anchor.

### Marginalizing $\mathbf x_s$ by Householder QR

When adding $\mathbf x_{k+1}$ causes the window to exceed $N$ intervals, $\mathbf x_s$ is marginalized out of **only the three factors that touch $\mathbf x_s$**: the old arrival cost, the kinematics of $\mathbf x_s$, and the transition $(s, s+1)$, linearized at the previous solution. Dropping untouched columns of $\mathbf x_{s+1}$ via $\mathbf S'_0$ *before* factorizing and applying one Householder QR factorization gives:

$$
\begin{bmatrix} \mathbf A_s & \mathbf A_{s+1}(\mathbf S'_0)^\top & \mathbf e \end{bmatrix} = \mathbf O
\begin{bmatrix} \mathsf T_{11} & \mathsf T_{12} & \mathbf t_1 \\ \mathbf 0 & \mathsf T_{22} & \mathbf t_2 \\ \mathbf 0 & \mathbf 0 & \ast \end{bmatrix}
\quad\Longrightarrow\quad
\mathbf W_0 \leftarrow \mathsf T_{22},\quad \mathbf c_0 \leftarrow \mathbf t_2,\quad \mathbf S_0 \leftarrow \mathbf S'_0 ,
$$

anchored at the current estimate of $\mathbf x_{s+1}$ (with Bloesch projecting $\mathsf T_{22}$ into invariant coordinates via $\mathbf W_0 = \mathsf T_{22}\boldsymbol\Xi^+$; see {doc}`bloesch_mhe`).

### Why QR Instead of Normal-Equation Schur Complement?

Algebraically, $\mathsf T_{22}^\top\mathsf T_{22}$ and $\mathsf T_{22}^\top\mathbf t_2$ equal the exact Schur complement on the 3-factor normal matrix $\boldsymbol\Lambda^{\mathrm m} = \mathbf A^\top\mathbf A$:

$$
\mathbf L_0 = \boldsymbol\Lambda^{\mathrm m}_{s+1,s+1} - \boldsymbol\Lambda^{\mathrm m}_{s+1,s}(\boldsymbol\Lambda^{\mathrm m}_{s,s})^{-1}\boldsymbol\Lambda^{\mathrm m}_{s,s+1},
\qquad
\mathbf b_0 = -\Big(\boldsymbol\eta^{\mathrm m}_{s+1} - \boldsymbol\Lambda^{\mathrm m}_{s+1,s}(\boldsymbol\Lambda^{\mathrm m}_{s,s})^{-1}\boldsymbol\eta^{\mathrm m}_s\Big).
$$

However, the position–velocity block of $\mathbf Q_j$ has condition number $\sim 12/\delta t^2$ ($4.8\times 10^5$ at 200 Hz, $3\times 10^6$ at 500 Hz). Forming $\mathbf A^\top\mathbf A$ **squares** this condition number and suffers catastrophic cancellation when subtracting $O(\delta t^{-3}\sigma_a^{-2})$ terms during every slide. Working directly on $\mathbf A$ with Householder QR preserves full precision slide after slide.

:::{warning}
**Six Common MHE Marginalization Mistakes (Avoided Here):**
1. **Marginalizing from the whole window's $\boldsymbol\Lambda$**: Double-counts every factor remaining inside the window. Only the three factors touching $\mathbf x_s$ enter marginalization.
2. **Using the smoothed marginal covariance of $\mathbf x_{s+1}$ as the new prior**: Already incorporates future measurements that remain inside the window.
3. **Dropping the linear offset $\mathbf c_0$**: Moves the prior mean arbitrarily onto the anchor.
4. **Diagonalizing $\mathbf L_0$**: Simultaneously destroys base–foot/bias correlations and invents spurious information along unobservable shifts.
5. **Assigning a prior to a newly touching-down foot at $t_{s+1}$**: Leaves no untouched slot; its coordinates must be excluded from $\mathbf S_0$.
6. **Placing initial feet with full correlated prior while keeping $\mathbf y_0$ in the window**: Double-counts $\mathbf y_0$ forever through every subsequent slide.
:::

---

## 3. Body-Frame Residuals & Window Observability

Consistency inside a window demands that non-arrival residuals $\mathbf A_r$ add **zero** information along the four unobservable directions $\mathbf U$ (3D translation + 1D yaw about gravity):

$$
\mathbf A_r\,\mathbf U = \mathbf 0 \qquad\text{at every linearization point (including noisy non-zero residuals).}
$$

- **Why body-frame residuals are essential**: Both Bloesch's and Hartley's transition and kinematic residuals are written in the **body frame**, making them strictly **invariant** under world translations and rotations about gravity — so $\mathbf A_r\mathbf U = \mathbf 0$ holds identically even away from zero residual. By contrast, world-frame residuals rotate/shear with the world (*equivariant*, not invariant): on noisy data, Gauss–Newton converts non-zero residuals into spurious yaw and position information that accumulates in the arrival cost.
- **How each window prevents arrival yaw leakage**:
  - **Bloesch MHE** transforms the arrival into **invariant coordinates** ({doc}`bloesch_mhe`), keeping yaw information frozen while preserving an exact scalar objective $J$.
  - **Hartley InMHE** freezes the arrival Jacobian at its anchor $\mathbf W_0\mathbf S_0$ ({doc}`hartley_inmhe`), keeping yaw information frozen at the cost of a first-estimate fixed point.

---

## 4. Exact EKF–MHE Equivalence Identities

A sliding-window MHE generalizes the Kalman filter. Understanding the exact cases where MHE reproduces a filter is the strongest verification of any factor or solver implementation.

![Full 216 s Consistency and EKF-MHE Equivalence on Unitree B1](/figures/readme/b1_ekf_vs_mhe.png)

*Full 216 s hardware run on Unitree B1 comparing Bloesch OC-EKF, Hartley InEKF, Bloesch MHE, and Hartley InMHE against motion capture.*

### Linear Gaussian Identities

For any linear Gaussian system $\mathbf x_{j+1} = \mathbf F_j\mathbf x_j + \mathbf w_j$, $\mathbf y_j = \mathbf H_j\mathbf x_j + \mathbf n_j$:

1. **One Kalman correction = one $N=0$ least-squares step**:

   $$
   \big[(\mathbf P_j^-)^{-1} + \mathbf H_j^\top\mathbf R_j^{-1}\mathbf H_j\big]\delta\mathbf x_j^\star = \mathbf H_j^\top\mathbf R_j^{-1}\boldsymbol\nu_j \iff \delta\mathbf x_j^\star = \mathbf K_j\boldsymbol\nu_j,\quad \boldsymbol\Lambda^{-1} = \mathbf P_j^+ .
   $$

2. **One Kalman prediction = one QR marginalization**:

   $$
   \mathbf Q_j^{-1} - \mathbf Q_j^{-1}\mathbf F_j\big((\mathbf P_j^+)^{-1} + \mathbf F_j^\top\mathbf Q_j^{-1}\mathbf F_j\big)^{-1}\mathbf F_j^\top\mathbf Q_j^{-1} = \big(\mathbf F_j\mathbf P_j^+\mathbf F_j^\top + \mathbf Q_j\big)^{-1} = (\mathbf P_{j+1}^-)^{-1} .
   $$

Hence on any linear Gaussian model, the MHE's newest state and covariance equal the Kalman filter's **for every horizon $N$** to machine rounding (while older states are RTS-smoothed).

### Nonlinear Filter Equivalence Checks

- **Bloesch MHE vs. EKF**: At $N = 0$, one Gauss–Newton step from a prior reproduces a **standard** EKF update exactly (mean and covariance assembled at the prior), and marginalizing a posterior + zero-residual transition reproduces a standard EKF prediction exactly. Over multiple steps (or against OC-EKF, which uses first-estimate points), Bloesch MHE relinearizes its non-invariant model across the window and differs slightly from OC-EKF.
- **Hartley InMHE vs. InEKF**: At $N = 0$ with one Gauss–Newton step, anchor arrival Jacobian, and corrected-foot kinematics frozen as linear models at the warm start, Hartley InMHE reproduces Hartley InEKF **step by step to machine rounding** — means, covariances, contact additions/removals, and deferred stale touchdowns included! Even with full re-linearization and $N = 10$, Hartley's near-linear invariant error structure makes InEKF and InMHE agree to three digits on both B1 and G1 ({doc}`../results/index`).

```{toctree}
:maxdepth: 2

bloesch_mhe
hartley_inmhe
solvers
```
