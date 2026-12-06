# Hartley $SE_{2+m}(3)$ Invariant MHE

Hartley's moving horizon estimator (`src/legged_estimation/estimators/hartley_inmhe.py`, `src/legged_estimation/problems/hartley/`, `cpp/src/hartley.cpp`) lifts the contact-aided right-invariant EKF {cite}`hartley2018contact,hartley2020contact` onto a sliding window on $SE_{2+m_j}(3)$ with exact zero-order hold transitions, dynamic contact chains, and an anchor-Jacobian arrival cost.

---

## 1. State, Left Increments & Dynamic Contact Chains

Each state $\mathbf x_j = (\mathbf X_j, \boldsymbol\theta_j)$ holds $\mathbf X_j \in SE_{2+m_j}(3)$ and bias vector $\boldsymbol\theta_j = (\mathbf b_\omega, \mathbf b_a) \in \mathbb R^6$ (21D in a quadruped trot, 27D in quadruple support), updated by the **left increment** in world coordinates:

$$
\mathbf x_j \boxplus \delta\mathbf x_j = \big(\operatorname{Exp}(\boldsymbol\delta)\,\mathbf X_j,\ \boldsymbol\theta_j + \delta\boldsymbol\theta\big),
\qquad
\mathbf x \boxminus \mathbf x' = \big(\operatorname{Log}(\mathbf X\mathbf X'^{-1}),\ \boldsymbol\theta - \boldsymbol\theta'\big).
$$

Note that $\delta\mathbf x$ is minus the InEKF right-invariant error $\operatorname{Log}(\hat{\mathbf X}\mathbf X^{-1})$ (truth relative to estimate) and shares the identical covariance.

Active contacts $\mathcal C'_j$ follow the exact same stale-aware rule as Hartley InEKF ({doc}`../ekf/hartley_inekf`):
- At a **fresh** sample, feet in $\mathcal C'_{j-1} \cap \mathcal C_j$ are **corrected**, new feet in $\mathcal C_j \setminus \mathcal C'_{j-1}$ are **added** (warm-started at $\mathbf p_{b,j} + {}^{\mathcal W}\mathbf R_{\mathcal B_j}\mathbf y_{i,j}$), and dropped feet are **removed**.
- At a **stale** sample, continuing feet receive no kinematic residual and touchdowns are deferred.
- Each stance episode forms a chain of foot variables linked by transitions over $\mathcal C'_j \cap \mathcal C'_{j+1}$; a lifted foot remains in earlier window nodes until marginalized out.

---

## 2. Group Transition Residual & Exact Jacobians

### Residual

Let $\pi$ project a state onto velocity, position, and the $m'_j$ feet common to $\mathcal C'_j \cap \mathcal C'_{j+1}$ (preserving group products), and let $f_j(\mathbf X_j, \boldsymbol\theta_j) = \mathbf D_j\mathcal S_{\delta t}(\mathbf X_j)\boldsymbol\Upsilon_j$ be the exact zero-order hold propagation ({doc}`../ekf/hartley_inekf`). The body-frame group transition residual is:

$$
\mathbf r_j = \operatorname{Log}\!\Big(f_j(\pi\mathbf X_j, \boldsymbol\theta_j)^{-1}\,\pi\mathbf X_{j+1}\Big) \in \mathbb R^{9 + 3m'_j},
\qquad
\mathbf e^{\mathrm f}_j = \big(\mathbf r_j,\ \boldsymbol\theta_{j+1} - \boldsymbol\theta_j\big) \in \mathbb R^{15 + 3m'_j}.
$$

Its covariance is the exact body-frame integrated noise $\mathbf Q^{\mathrm L}_j$ from scaled Van Loan exponentiation (or Lyapunov power series in the C++ kernel), evaluated **once** at the solved bias $\boldsymbol\theta_j$ with each continuing foot contributing an independent block $s_{i,j}\sigma_c^2\delta t\,\mathbb I_3$. Because feet decouple completely from base and bias rows in $\mathbf Q^{\mathrm L}_j$, dropping non-continuing feet is the **exact** limit of infinite slip density — not an approximation.

### Exact Jacobians

Writing $\mathbf F_j = f_j(\pi\mathbf X_j, \boldsymbol\theta_j)$ and $\mathbf B_j$ for the bias block of $\boldsymbol\Phi^{\mathrm L}_j = \exp(\mathbf A^{\mathrm L}\delta t)$ (evaluated at the **current iterate** so derivatives remain exact):

| Residual | With respect to $\delta\mathbf x_j$ | With respect to $\delta\mathbf x_{j+1}$ |
| :--- | :--- | :--- |
| $\mathbf r_j$ | $\boldsymbol\delta$: $-\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}\boldsymbol\Phi_g$; $\delta\boldsymbol\theta$: $-\mathbf J_l^{-1}(\mathbf r_j)\,\mathbf B_j$ | $\boldsymbol\delta$: $\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}$ |
| $\boldsymbol\theta_{j+1} - \boldsymbol\theta_j$ | $\delta\boldsymbol\theta$: $-\mathbb I_6$ | $\delta\boldsymbol\theta$: $\mathbb I_6$ |

::::{dropdown} Derivation of Hartley transition Jacobians
- **On $\delta\mathbf x_{j+1}$**: Left-perturbing $\pi\mathbf X_{j+1}$ inserts $\operatorname{Exp}(\boldsymbol\delta)$ before $\pi\mathbf X_{j+1}$, which moves across to the right via $\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}$, giving $\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}$.
- **On group $\delta\mathbf X_j$**: Because $f_j(\operatorname{Exp}(\boldsymbol\delta)\mathbf X) = \operatorname{Exp}(\boldsymbol\Phi_g\boldsymbol\delta)f_j(\mathbf X)$ exactly, inverting places $\operatorname{Exp}(-\boldsymbol\Phi_g\boldsymbol\delta)$ in front of $\pi\mathbf X_{j+1}$, giving $-\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}\boldsymbol\Phi_g$.
- **On bias $\delta\boldsymbol\theta_j$**: To first order $f_j(\mathbf X, \boldsymbol\theta + \delta\boldsymbol\theta) \approx f_j(\mathbf X, \boldsymbol\theta)\operatorname{Exp}(\mathbf B_j\delta\boldsymbol\theta)$, which left-multiplies $\mathbf F_j^{-1}\pi\mathbf X_{j+1}$ by $\operatorname{Exp}(-\mathbf B_j\delta\boldsymbol\theta)$, giving $-\mathbf J_l^{-1}(\mathbf r_j)\mathbf B_j$.
::::

---

## 3. Kinematic Residuals

For each contact $i \in \mathcal K_j$ (every corrected and added contact at a fresh sample; none at a stale sample), the body-frame kinematic residual changes under a left increment as

$$
\mathbf e^{\mathrm y}_{i,j}\big(\operatorname{Exp}(\boldsymbol\delta)\mathbf X_j\big) = \mathbf e^{\mathrm y}_{i,j}(\mathbf X_j) - ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top\mathbf J_r(\boldsymbol\delta_R)\big(\boldsymbol\delta_{c_i} - \boldsymbol\delta_p\big),
$$

giving an exact Jacobian with **zero attitude column** at every iterate:

$$
\frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\boldsymbol\delta_p} = ({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top, \qquad
\frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\boldsymbol\delta_{c_i}} = -({}^{\mathcal W}\mathbf R_{\mathcal B_j})^\top.
$$

Stacked over $\mathcal K_j$ with $\mathbf R_j$, Hartley InMHE natively handles coupled-chain touchdowns (where Hartley InEKF refuses the step). For exact $N = 0$ InEKF parity checks only, the reference solver also supports freezing corrected contacts as linear models $\mathbf e_0 + \mathbf J_0(\mathbf x_j \boxminus \mathbf x_{\mathrm{lin}})$ at their warm start.

---

## 4. Anchor-Jacobian Arrival Cost & First-Estimate Fixed Point

In Hartley's window, the arrival coordinates are the left difference from the anchor:

$$
\boldsymbol\xi_s = \mathbf x_s \boxminus \mathbf x^{\mathrm a} = \big(\operatorname{Log}(\mathbf X_s(\mathbf X^{\mathrm a})^{-1}),\ \boldsymbol\theta_s - \boldsymbol\theta^{\mathrm a}\big),
\qquad
\mathbf e^0(\mathbf x_s) = \mathbf W_0\,\mathbf S_0\,\boldsymbol\xi_s + \mathbf c_0 .
$$

The exact derivative of $\boldsymbol\xi_s$ with respect to a left increment at $\mathbf x_s$ is $\operatorname{blockDiag}(\mathbf J_l^{-1}(\boldsymbol\xi_{s,X}), \mathbb I_6)$. However, expanding $\mathbf J_l^{-1}(\boldsymbol\xi)\mathbf u_\psi = \mathbf u_\psi - \tfrac12[\boldsymbol\xi, \mathbf u_\psi] + \cdots$ along the yaw direction $\mathbf u_\psi$ reveals:

$$
[\boldsymbol\xi, \mathbf u_\psi] = \big(\boldsymbol\xi_R \times \mathbf e_z,\ \boldsymbol\xi_v \times \mathbf e_z,\ \boldsymbol\xi_p \times \mathbf e_z,\ \boldsymbol\xi_{c_i} \times \mathbf e_z, \dots\big),
$$

which projects directly onto **observable** roll, pitch, velocity, and relative-foot components! Using the exact derivative $\mathbf J_l^{-1}$ would therefore leak spurious yaw information at every relinearization away from the anchor.

### The First-Estimate Fixed Point

To eliminate this yaw leak completely — matching what the InEKF does by omitting a $\mathbf J_l$ covariance reset — Hartley's window evaluates the arrival Jacobian **at the anchor** ($\mathbf J_l^{-1}(\mathbf 0) = \mathbb I$):

$$
\frac{\partial\mathbf e^0}{\partial\delta\mathbf x_s}\bigg|_{\mathrm{FE}} = \mathbf W_0\,\mathbf S_0,
$$

while the residual value $\mathbf e^0(\mathbf x_s)$ still moves with $\mathbf x_s$. Writing $\mathbf A_{\mathrm{FE}}$ for $\mathbf A$ with these anchor arrival rows, the estimate is defined by the **first-estimate fixed-point condition**:

$$
\mathbf F(\mathbf x^\star_{s:k}) = \mathbf A_{\mathrm{FE}}(\mathbf x^\star_{s:k})^\top\,\mathbf e(\mathbf x^\star_{s:k}) = \mathbf 0 .
$$

:::{important}
**Consequence: Hartley's window minimizes no scalar cost.**
Because $\mathbf A_{\mathrm{FE}}^\top \mathbf e$ is not the gradient of $J$ (nor of any other scalar function $\Phi$), no merit function exists to gate line search — every solver takes full Gauss–Newton steps, and Fatrop/acados must wrap Hartley's window in an outer Gauss–Newton loop ({doc}`solvers`). Furthermore, in differentiable MHE calibration ({doc}`../calibration/differentiation`), $\partial\mathbf F/\partial\delta\mathbf x$ is **asymmetric**, so implicit differentiation assumes no symmetry.
:::

::::{dropdown} Proof that $\mathbf F = \mathbf A_{\mathrm{FE}}^\top\mathbf e$ is not the gradient of any function
Holding all states except $\mathbf x_s$ fixed, write $\mathbf z = \mathbf x_s \boxminus \mathbf x^{\mathrm a}$ so $\partial\mathbf z/\partial\delta\mathbf x_s = \mathbf M(\mathbf z) = \operatorname{blockDiag}(\mathbf J_l^{-1}(\mathbf z_X), \mathbb I_6)$. With $\mathbf g(\mathbf z) = \nabla_{\mathbf z} J$, the block of $\mathbf F$ on $\mathbf x_s$ satisfies

$$
\mathbf M^{-\top}\mathbf F_s = \mathbf g + (\mathbf M^{-\top} - \mathbb I)\,\mathbf S_0^\top\mathbf W_0^\top\mathbf e^0
= \mathbf g + \tfrac12\operatorname{blockDiag}(\operatorname{ad}_{\mathbf z_X}^\top, \mathbf 0)\,\mathbf S_0^\top\mathbf W_0^\top\mathbf e^0 + O(\lVert\mathbf z\rVert^2\lVert\mathbf e^0\rVert).
$$

For any tangent vector $\mathbf w$, $\operatorname{ad}_{\mathbf z}^\top\mathbf w = \mathbf N(\mathbf w)\mathbf z$ where $\mathbf N(\mathbf w)^\top = -\mathbf N(\mathbf w)$ is **skew-symmetric**. At the anchor ($\mathbf z = \mathbf 0$), the Jacobian of $\mathbf M^{-\top}\mathbf F_s$ equals the symmetric Hessian $\nabla^2 J$ plus the non-zero skew-symmetric matrix $\tfrac12\operatorname{blockDiag}(\mathbf N(\mathbf w), \mathbf 0)$ whenever the arrival's linear term $\mathbf b_0 = \mathbf W_0^\top\mathbf c_0$ has a group component. By Poincaré's lemma, a vector field with an asymmetric Jacobian cannot be the gradient of any scalar potential.
::::

---

## 5. Working Frame, First Arrival & Literature Context

### 30 m Working Frame

After every slide, if the warm-started newest base satisfies $\lVert\mathbf p_b\rVert > 30\ \mathrm m$, the entire window (states, anchor, and origin tracker $\mathbf o$) translates by $\mathbf G = (\mathbb I, \mathbf 0, -\mathbf p_b, \dots, -\mathbf p_b)$. Transition and kinematic residuals are strictly unchanged by invariance; the arrival updates its Jacobian to $\mathbf W_0\mathbf S_0\operatorname{blockDiag}(\operatorname{Ad}_{\mathbf G}^{-1}, \mathbb I_6)$ (modifying only attitude columns). This keeps left-increment lever arms bounded at $\le 30\ \mathrm m$ regardless of distance travelled.

### First Arrival & One-Step Algorithm

Hartley's first arrival holds the 15D base-and-bias prior $\mathbf P_0 = \mathbf M_{15}\mathbf P_{\mathrm{base}}\mathbf M_{15}^\top = \mathbf L\mathbf L^\top$ with $\mathbf W_0 = \mathbf L^{-1}$, $\mathbf c_0 = \mathbf 0$, and $\mathbf S_0$ masking out all initial feet (which are placed once by their kinematic residuals at $t_0$).

:::{admonition} Algorithm: One Step of Hartley InMHE ($k \to k + 1$)
:class: note

1. **Warm start & contacts**: Classify contact events from $(\mathcal C'_k, \mathcal C_{k+1}, \mathrm{fresh}_{k+1})$; propagate continuing feet via $\mathbf x_{k+1} = f_k(\pi\mathbf x_k)$ and place added feet at $\mathbf p_b + {}^{\mathcal W}\mathbf R_{\mathcal B}\mathbf y_{i,k+1}$.
2. **Append transition factor**: Evaluate $\mathbf Q^{\mathrm L}_k$ once at solved $\boldsymbol\theta_k$ over continuing feet $\mathcal C'_k \cap \mathcal C'_{k+1}$ and freeze whitener.
3. **Append kinematic factor**: Stack $\mathbf e^{\mathrm y}_{k+1}$ over corrected + added feet at fresh samples (none at stale samples).
4. **Slide & recentre**: If window exceeds $N$ intervals, QR-marginalize $\mathbf x_s$ keeping columns $\mathbf S'_0$ (base, biases, feet in $\mathcal C'_s \cap \mathcal C'_{s+1}$) into $(\mathbf W_0, \mathbf c_0)$ anchored at $\mathbf x_{s+1}$. Recentre working frame if $\lVert\mathbf p_{b,k+1}\rVert > 30\ \mathrm m$.
5. **Solve**: Iterate full Gauss–Newton steps toward $\mathbf A_{\mathrm{FE}}^\top\mathbf e = \mathbf 0$ via Chain-QR GN (`converged` or `p3`), or outer GN loop over Fatrop/acados ({doc}`solvers`).
6. **Output**: Map $\mathbf x^\star_{k+1}$ and covariance back from working frame to $\mathcal W$ by $\mathbf G_{\mathbf o}$.
:::

### Relation to Prior Invariant Smoothers

Unlike *Invariant Smoothing* {cite}`chauchat2018invariant` (which uses right increments and sets residual-dependent $\mathbf J^{-1}$ factors to identity — leaking yaw on Hartley's model where $\mathbf U$ is not constant in right increments) and *Yoon et al.* {cite}`yoon2024invariant` (which uses world-frame residuals, frozen-attitude propagation, and all-foot states), Hartley InMHE here retains the exact InEKF physics, body-frame invariant residuals with exact $\mathbf J_r^{-1}/\mathbf J_l^{-1}$ Jacobians, dynamic contact states, and first-estimate anchoring exclusively on the arrival cost.
