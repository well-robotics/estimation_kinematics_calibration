# Extended Kalman Filters (EKF)

`legged_estimation` implements two contact-aided proprioceptive Kalman filters: **Bloesch's Observability-Constrained EKF (OC-EKF)** {cite}`bloesch2012state` and **Hartley's Contact-Aided Right-Invariant EKF (InEKF)** on $SE_{2+m}(3)$ {cite}`hartley2018contact,hartley2020contact`.

Both filters share the exact same frames, sensor models, continuous-time physics ({doc}`../foundations/mathematical_preliminaries`), and torque-only GMO contact front end ({doc}`../foundations/contact_gmo`). They differ strictly in **four inference choices**:

| Design Choice | Bloesch OC-EKF | Hartley $SE_{2+m}(3)$ InEKF |
| :--- | :--- | :--- |
| **State representation** | Holds all $n_c$ feet at all times (stance and swing); fixed dimension $15 + 3n_c$ | Holds base + $m \le n_c$ active stance feet as one $SE_{2+m}(3)$ matrix + $\mathbb R^6$ biases; dynamic dimension $15 + 3m$ |
| **Error coordinates** | Additive vectors + right attitude perturbation in body frame $\mathcal B$: ${}^{\mathcal W}\mathbf R_{\mathcal B} = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\operatorname{Exp}(\delta\boldsymbol\theta)$ | Logarithm of right-invariant error $\boldsymbol\eta = \hat{\mathbf X}\mathbf X^{-1}$ in world frame $\mathcal W$ + additive bias error |
| **Linearization & consistency** | State-dependent Jacobians repaired via **first-estimate (observability-constrained) linearization** with virtual inputs | Constant measurement Jacobian and state-independent group transition keep unobservable directions invariant with no repair |
| **Discretization** | Position and velocity hold attitude fixed at start of step; closed-form $\mathbf Q_{\mathcal B,k}$ | Exact zero-order hold via $\boldsymbol\Gamma_0, \boldsymbol\Gamma_1, \boldsymbol\Gamma_2$; exact process noise via scaled Van Loan exponential |
| **Contact switching** | Finite large swing density $\boldsymbol\Sigma_c^{\mathrm{sw}}$ in $\mathbf Q_k$; swing feet measured every sample | Exact marginalization at lift-off and state augmentation at touchdown |

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Bloesch OC-EKF
:link: bloesch_ekf
:link-type: doc

Fixed-size $15 + 3n_c$ state, closed-form process noise, finite swing density bound, and observability-constrained first-estimate linearization.
:::

:::{grid-item-card} Hartley InEKF (Default)
:link: hartley_inekf
:link-type: doc

Group-affine $SE_{2+m}(3)$ state, exact Van Loan noise integral, relative-coordinate covariance, 30 m working frame, and automatic yaw consistency.
:::
::::

---

## Observability & Consistency

### What Cannot Be Observed

The sensors measure specific forces, angular rates, and foot positions relative to the body. Translating the entire world by $\mathbf t \in \mathbb R^3$ or rotating it about gravity by ${}^{\mathcal W'}\mathbf R_{\mathcal W}$ (so ${}^{\mathcal W'}\mathbf R_{\mathcal W}\mathbf g = \mathbf g$) leaves every IMU and kinematic measurement strictly invariant:

$$
\mathbf p_b \mapsto {}^{\mathcal W'}\mathbf R_{\mathcal W}\,\mathbf p_b + \mathbf t, \quad
\mathbf v_b \mapsto {}^{\mathcal W'}\mathbf R_{\mathcal W}\,\mathbf v_b, \quad
{}^{\mathcal W}\mathbf R_{\mathcal B} \mapsto {}^{\mathcal W'}\mathbf R_{\mathcal W}\,{}^{\mathcal W}\mathbf R_{\mathcal B}, \quad
\mathbf p_{c_i} \mapsto {}^{\mathcal W'}\mathbf R_{\mathcal W}\,\mathbf p_{c_i} + \mathbf t,
$$

with biases unchanged. Hence **3D absolute position and 1D yaw** form a 4-dimensional **unobservable subspace** $\mathbf U$. Away from degenerate motions (such as zero rotation or rotation solely perpendicular to gravity), everything else is observable whenever at least one foot is in stance: roll, pitch, body-frame velocity ${}^{\mathcal B}\mathbf v_b$, both IMU biases, and body-frame foot positions ${}^{\mathcal B}\mathbf r_{b,c_i}$.

Written in each filter's error coordinates, the 4 unobservable directions are:

$$
\mathbf U_{\mathrm{Bloesch}}(\mathbf x) =
\begin{bmatrix}
\mathbb I_3 & \mathbf e_z \times \mathbf p_b \\
\mathbf 0 & \mathbf e_z \times \mathbf v_b \\
\mathbf 0 & ({}^{\mathcal W}\mathbf R_{\mathcal B})^\top\mathbf e_z \\
\mathbb I_3 & \mathbf e_z \times \mathbf p_{c_i} \\
\mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0
\end{bmatrix} \in \mathbb R^{(15+3n_c)\times 4},
\qquad
\mathbf U_{\mathrm{Hartley}} =
\begin{bmatrix}
\hat{\mathbf g} & \mathbf 0 \\
\mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbb I_3 \\
\mathbf 0 & \mathbb I_3 \\
\mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0
\end{bmatrix} \in \mathbb R^{(15+3m)\times 4}.
$$

Notice the fundamental structural contrast:
- $\mathbf U_{\mathrm{Bloesch}}(\mathbf x)$ **depends on the state** because world-frame velocities and footholds turn with yaw.
- $\mathbf U_{\mathrm{Hartley}}$ is **strictly constant** because both world translations and rotations about gravity are left multiplications by fixed $SE_{2+m}(3)$ elements. At any common estimate, the first-order coordinate map $\mathbf M$ ({doc}`hartley_inekf`) carries $\mathbf U_{\mathrm{Bloesch}}(\hat{\mathbf x})$ onto $\mathbf U_{\mathrm{Hartley}}$ up to sign.

### Why a Standard EKF Becomes Overconfident in Yaw

A consistent linearized filter must never gain Fisher information along $\mathbf U$. Step by step, the local observability matrix $[\mathbf H_k;\ \mathbf H_{k+1}\mathbf F_k;\ \mathbf H_{k+2}\mathbf F_{k+1}\mathbf F_k;\ \dots]$ annihilates $\mathbf U_k$ if

$$
\mathbf H_k\,\mathbf U_k = \mathbf 0 \qquad\text{and}\qquad \mathbf F_k\,\mathbf U_k = \mathbf U_{k+1} .
$$

For Bloesch's model, each condition holds at a single state: $\mathbf H(\mathbf x)\mathbf U(\mathbf x) = \mathbf 0$ and $\mathbf F(\mathbf x)\mathbf U(\mathbf x) = \mathbf U(\mathbf f(\mathbf x))$. However, a **standard EKF** evaluates $\mathbf H_k$ at the **prior** $\hat{\mathbf x}_k^-$ and $\mathbf F_k$ at the **posterior** $\hat{\mathbf x}_k^+$. Because $\mathbf U(\hat{\mathbf x}_k^-) \neq \mathbf U(\hat{\mathbf x}_k^+)$, measurement noise breaks the chain, making yaw appear spuriously observable: its variance collapses without true information and corrupts the coupled roll/pitch/velocity estimates over time.

### How Each Filter Maintains Consistency

- **Bloesch OC-EKF** evaluates both $\mathbf F_k^*$ and $\mathbf H_k^*$ along one **first-estimate chain** $\mathbf x_k^*$ linked by virtual inputs ({doc}`bloesch_ekf`), restoring $\mathbf H_k^*\mathbf U(\mathbf x_k^*) = \mathbf 0$ and $\mathbf F_k^*\mathbf U(\mathbf x_k^*) = \mathbf U(\mathbf x_{k+1}^*)$ exactly on every state except swinging feet (whose large swing density keeps leakage negligible).
- **Hartley InEKF** satisfies all three invariance identities **automatically at every estimate** — even with IMU biases included:

  $$
  \boldsymbol\Phi_k\,\mathbf U = \mathbf U, \qquad \mathbf H_i\,\mathbf U = \mathbf 0, \qquad \mathbf F_{\mathrm a}\,\mathbf U_m = \mathbf U_{m+1},
  $$

  because $[\mathbf g]_\times \hat{\mathbf g} = \mathbf 0$, the bias rows of $\mathbf U$ are zero (so state-dependent bias columns of $\boldsymbol\Phi_k$ never touch $\mathbf U$), and foot augmentation copies position rows. Both the relative-coordinate transform $\mathbf D$ and the 30 m working-frame translation $\mathbf G_{\mathbf t}$ preserve $\operatorname{span}(\mathbf U)$ exactly.

---

## Implementation Verification Identities

Every implementation of the two filters must satisfy these invariants to machine rounding (verified in `tests/models/` and `tests/estimators/test_filters.py`):

- **Bloesch OC-EKF**: $\mathbf F_k$ and $\mathbf H_k$ are exact derivatives of $\mathbf f$ and $\mathbf h$ in right-error coordinates; $\mathbf Q_{\mathcal B,k}$ matches the Van Loan integral of frozen-attitude dynamics; $\mathbf H(\mathbf x)\mathbf U(\mathbf x) = \mathbf 0$; $\mathbf F_k^*\mathbf U(\mathbf x_k^*) = \mathbf U(\mathbf x_{k+1}^*)$ on all non-swing rows.
- **Hartley InEKF**: $\boldsymbol\Phi_k$ is the exact Jacobian of $f_k$ in $(\boldsymbol\xi, \boldsymbol\zeta)$ coordinates with constant group block $\boldsymbol\Phi_g$; $\mathbf Q^{\mathrm L}_k \succ 0$ with foot blocks $s_{i,k}\sigma_c^2\delta t\,\mathbb I_3$; $\mathbf X\operatorname{Exp}(\boldsymbol\xi)\mathbf X^{-1} = \operatorname{Exp}(\operatorname{Ad}_{\mathbf X}\boldsymbol\xi)$; $\boldsymbol\Phi_k\mathbf U = \mathbf U$, $\mathbf H\mathbf U = \mathbf 0$, $\mathbf F_{\mathrm a}\mathbf U_m = \mathbf U_{m+1}$; and the position block column of $\boldsymbol\Phi^{\mathrm r}_k$ is identically $\mathbf e_p$.
- **Both filters**: $\mathbf P$ remains symmetric positive definite at every step.

```{toctree}
:maxdepth: 2

bloesch_ekf
hartley_inekf
```
