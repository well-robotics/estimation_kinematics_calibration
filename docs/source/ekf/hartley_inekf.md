# Hartley $SE_{2+m}(3)$ Invariant EKF

This page derives Hartley's contact-aided right-invariant extended Kalman filter (InEKF) {cite}`hartley2018contact,hartley2020contact,barrau2017invariant` (`src/legged_estimation/estimators/hartley_inekf.py`, `deploy/online_core/src/hartley_inekf.cpp`), which is the default on-robot filter for both Unitree B1 and Unitree G1. See {doc}`../foundations/mathematical_preliminaries` for $SE_{2+m}(3)$ primitives and {doc}`../reference/papers` for equation mapping and paper errata.

---

## 1. Active Contact Set, State & Right-Invariant Error

### Dynamic Active Contacts $\mathcal C'_k$

Hartley's state holds a foot **only while it is in contact**. Accounting for repeated (stale) joint packets ({doc}`../foundations/mathematical_preliminaries`), the active contact set $\mathcal C'_k$ after step $t_k$ obeys (with $\mathcal C'_{-1} = \emptyset$):

$$
\mathcal C'_k = \mathcal C_k \wedge \big(\mathcal C'_{k-1} \vee \mathrm{fresh}_k\big),
$$

sorting every foot into one of six cases at $t_k$:

| In state ($\mathcal C'_{k-1}$) | Flagged ($\mathcal C_k$) | Fresh ($\mathrm{fresh}_k$) | Action at $t_k$ |
| :---: | :---: | :---: | :--- |
| Yes | Yes | Yes | **Correct** state with $\mathbf y_{i,k}$ |
| Yes | Yes | No | **Keep** foot without correction |
| Yes | No | Either | **Remove** (marginalize) foot; ignore $\mathbf y_{i,k}$ |
| No | Yes | Yes | **Add** (augment) foot placed by $\mathbf y_{i,k}$ |
| No | Yes | No | **Defer** addition to next fresh sample if still flagged |
| No | No | Either | Do nothing |

Within every step, corrections execute first, followed by removals, then additions.

### Matrix Lie Group State & Error

The state consists of one matrix Lie group element and the 6D bias vector (gyroscope bias first):

$$
\mathbf X_k =
\begin{bmatrix}
{}^{\mathcal W}\mathbf R_{\mathcal B} & \mathbf v_b & \mathbf p_b & \mathbf p_{c_{i_1}} & \cdots & \mathbf p_{c_{i_m}} \\
\mathbf 0 & & & \mathbb I_{2+m} & &
\end{bmatrix}_{t_k} \in SE_{2+m}(3),
\qquad
\mathbf b_k = (\mathbf b_\omega, \mathbf b_a)\big|_{t_k} \in \mathbb R^6,
$$

with active feet ordered by addition time (ties broken by leg order). Uncertainty is tracked via the logarithm of the **right-invariant error** $\boldsymbol\eta = \hat{\mathbf X}\mathbf X^{-1}$ in world coordinates and an additive bias difference:

$$
\boldsymbol\eta = \hat{\mathbf X}\mathbf X^{-1} = \operatorname{Exp}(\boldsymbol\xi), \qquad
\boldsymbol\xi = (\boldsymbol\xi_R,\ \boldsymbol\xi_v,\ \boldsymbol\xi_p,\ \boldsymbol\xi_{c_{i_1}}, \dots, \boldsymbol\xi_{c_{i_m}}) \in \mathbb R^{9+3m}, \qquad
\boldsymbol\zeta = \hat{\mathbf b} - \mathbf b = (\boldsymbol\zeta_\omega, \boldsymbol\zeta_a).
$$

Both errors represent *estimate relative to truth*: $\mathbf X = \operatorname{Exp}(-\boldsymbol\xi)\hat{\mathbf X}$ and $\mathbf b = \hat{\mathbf b} - \boldsymbol\zeta$. Because the deterministic IMU process is **group affine** ($f(\mathbf X_1\mathbf X_2) = f(\mathbf X_1)\mathbf X_2 + \mathbf X_1 f(\mathbf X_2) - \mathbf X_1 f(\mathbf I)\mathbf X_2$) and kinematics are **right-invariant observations** ($\mathbf Y = \mathbf X^{-1}\mathbf s$), the group-error dynamics and measurement Jacobian are completely trajectory-independent (with biases, only the bias transition columns depend on the estimate — the *imperfect InEKF*).

:::{note}
**First-order map between Bloesch and Hartley errors.**
At a common estimate, the left increment $-(\boldsymbol\xi, \boldsymbol\zeta) = \mathbf M\,\delta\mathbf x$ relates to Bloesch's error $\delta\mathbf x$ via:

$$
\boldsymbol\xi_R = -{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\delta\boldsymbol\theta,\quad
\boldsymbol\xi_v = -\delta\mathbf v_b - [\hat{\mathbf v}_b]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\delta\boldsymbol\theta,\quad
\boldsymbol\xi_p = -\delta\mathbf p_b - [\hat{\mathbf p}_b]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\delta\boldsymbol\theta,\quad
\boldsymbol\xi_{c_i} = -\delta\mathbf p_{c_i} - [\hat{\mathbf p}_{c_i}]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\delta\boldsymbol\theta,
$$

with biases sign-flipped and reordered. Covariances must always be mapped by $\mathbf M\mathbf P\mathbf M^\top$ — never copied entry-by-entry — so lever arms correctly project attitude uncertainty into velocity, position, and foot blocks.
:::

---

## 2. Exact Zero-Order Hold Mean Propagation

Holding the bias-corrected IMU reading $({}^{\mathcal B}\hat{\boldsymbol\omega}_k, {}^{\mathcal B}\hat{\mathbf a}_k)$ constant over $[t_k, t_{k+1})$ and integrating the continuous dynamics **exactly** yields:

$$
\begin{aligned}
{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_{k+1}}^- &= {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\,\boldsymbol\Gamma_0, \\
\hat{\mathbf v}_{b,k+1}^- &= \hat{\mathbf v}_{b,k}^+ + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\,\boldsymbol\Gamma_1\,{}^{\mathcal B}\hat{\mathbf a}_k + \mathbf g\,\delta t, \\
\hat{\mathbf p}_{b,k+1}^- &= \hat{\mathbf p}_{b,k}^+ + \delta t\,\hat{\mathbf v}_{b,k}^+ + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\,\boldsymbol\Gamma_2\,{}^{\mathcal B}\hat{\mathbf a}_k + \tfrac12\mathbf g\,\delta t^2, \\
\hat{\mathbf p}_{c_i,k+1}^- &= \hat{\mathbf p}_{c_i,k}^+, \qquad \hat{\mathbf b}_{k+1}^- = \hat{\mathbf b}_k^+,
\end{aligned}
$$

with $\boldsymbol\Gamma_n = \boldsymbol\Gamma_n({}^{\mathcal B}\hat{\boldsymbol\omega}_k, \delta t)$. This map $f_k$ factors into three exact group operations:

$$
f_k(\mathbf X) = \mathbf D_k\,\mathcal S_{\delta t}(\mathbf X)\,\boldsymbol\Upsilon_k, \qquad
\mathbf D_k = \big(\mathbb I,\ \mathbf g\,\delta t,\ \tfrac12\mathbf g\,\delta t^2,\ \mathbf 0, \dots\big), \qquad
\boldsymbol\Upsilon_k = \big(\boldsymbol\Gamma_0,\ \boldsymbol\Gamma_1{}^{\mathcal B}\hat{\mathbf a}_k,\ \boldsymbol\Gamma_2{}^{\mathcal B}\hat{\mathbf a}_k,\ \mathbf 0, \dots\big),
$$

where $\mathcal S_{\delta t}(\mathbf X) = (\mathbf R, \mathbf v_b, \mathbf p_b + \delta t\,\mathbf v_b, \mathbf p_{c_i}, \dots)$ is a group automorphism. Consequently, any left perturbation passes through $f_k$ with a **state- and input-independent** group transition $\boldsymbol\Phi_g$:

$$
f_k\big(\operatorname{Exp}(\boldsymbol\delta)\,\mathbf X\big) = \operatorname{Exp}(\boldsymbol\Phi_g\boldsymbol\delta)\,f_k(\mathbf X),
\qquad
\boldsymbol\Phi_g =
\begin{bmatrix}
\mathbb I_3 & & & \\
[\mathbf g]_\times\delta t & \mathbb I_3 & & \\
\tfrac12[\mathbf g]_\times\delta t^2 & \delta t\,\mathbb I_3 & \mathbb I_3 & \\
 & & & \mathbb I_{3m}
\end{bmatrix}.
$$

---

## 3. Body-Frame LTI Error Dynamics, Transition $\boldsymbol\Phi_k$ & Exact Van Loan $\mathbf Q_k$

### Body-Frame Error Coordinates

Transforming the error to body coordinates $\boldsymbol\varepsilon = \operatorname{Ad}_{\hat{\mathbf X}}^{-1}\boldsymbol\xi$ (the left-invariant error $\mathbf X^{-1}\hat{\mathbf X}$) eliminates the state from the continuous error dynamics entirely, producing a **constant-coefficient linear time-invariant (LTI) system** over each ZOH interval:

$$
\frac{\mathrm d}{\mathrm dt}\begin{bmatrix}\boldsymbol\varepsilon \\ \boldsymbol\zeta\end{bmatrix} = \mathbf A^{\mathrm L}\begin{bmatrix}\boldsymbol\varepsilon \\ \boldsymbol\zeta\end{bmatrix} + \mathbf n ,
\qquad
\mathbf A^{\mathrm L} =
\begin{bmatrix}
-[{}^{\mathcal B}\hat{\boldsymbol\omega}]_\times & \mathbf 0 & \mathbf 0 & \mathbf 0 & -\mathbb I_3 & \mathbf 0 \\
-[{}^{\mathcal B}\hat{\mathbf a}]_\times & -[{}^{\mathcal B}\hat{\boldsymbol\omega}]_\times & \mathbf 0 & \mathbf 0 & \mathbf 0 & -\mathbb I_3 \\
\mathbf 0 & \mathbb I_3 & -[{}^{\mathcal B}\hat{\boldsymbol\omega}]_\times & \mathbf 0 & \mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & -[{}^{\mathcal B}\hat{\boldsymbol\omega}]_\times & \mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0
\end{bmatrix},
$$

with noise density $\mathbf Q_c = \operatorname{blockDiag}\big(\sigma_\omega^2\mathbb I_3,\ \boldsymbol\Sigma_a,\ \mathbf 0_3,\ s_{i_1,k}\sigma_c^2\mathbb I_3, \dots, s_{i_m,k}\sigma_c^2\mathbb I_3,\ \sigma_{b_\omega}^2\mathbb I_3,\ \sigma_{b_a}^2\mathbb I_3\big)$. World and body errors are related at $t_k$ by $\mathbf T_k = \operatorname{blockDiag}(\operatorname{Ad}_{\hat{\mathbf X}_k}, \mathbb I_6)$.

::::{dropdown} Derivation of $\mathbf A^{\mathrm L}$
Let $\mathbf E = \mathbf X^{-1}\hat{\mathbf X} = \operatorname{Exp}(\boldsymbol\varepsilon)$, with $\mathbf E_R = \mathbf R^\top\hat{\mathbf R} \approx \mathbb I + [\boldsymbol\varepsilon_R]_\times$ and translation columns $\boldsymbol\varepsilon_v \approx \mathbf R^\top(\hat{\mathbf v}_b - \mathbf v_b)$, $\boldsymbol\varepsilon_p \approx \mathbf R^\top(\hat{\mathbf p}_b - \mathbf p_b)$, $\boldsymbol\varepsilon_{c_i} \approx \mathbf R^\top(\hat{\mathbf p}_{c_i} - \mathbf p_{c_i})$. Since $\hat{\boldsymbol\omega} - \boldsymbol\omega = -\boldsymbol\zeta_\omega + \mathbf n_\omega$ and $\hat{\mathbf a} - \mathbf a = -\boldsymbol\zeta_a + \mathbf n_a$:
- Attitude: $\dot{\mathbf E}_R = -[\boldsymbol\omega]_\times\mathbf E_R + \mathbf E_R[\hat{\boldsymbol\omega}]_\times \implies \dot{\boldsymbol\varepsilon}_R = -[\hat{\boldsymbol\omega}]_\times\boldsymbol\varepsilon_R - \boldsymbol\zeta_\omega + \mathbf n_\omega$.
- Velocity: Gravity cancels in $\dot{\hat{\mathbf v}}_b - \dot{\mathbf v}_b$, giving $\dot{\boldsymbol\varepsilon}_v = -[\hat{\mathbf a}]_\times\boldsymbol\varepsilon_R - [\hat{\boldsymbol\omega}]_\times\boldsymbol\varepsilon_v - \boldsymbol\zeta_a + \mathbf n_a$.
- Position and feet: $\dot{\boldsymbol\varepsilon}_p = \boldsymbol\varepsilon_v - [\hat{\boldsymbol\omega}]_\times\boldsymbol\varepsilon_p$ and $\dot{\boldsymbol\varepsilon}_{c_i} = -[\hat{\boldsymbol\omega}]_\times\boldsymbol\varepsilon_{c_i} \pm \mathbf n_{c_i}$.
::::

### Exact Transition $\boldsymbol\Phi_k$ & Scaled Van Loan Process Noise $\mathbf Q_k$

One $30\times 30$ Van Loan matrix exponential {cite}`vanloan1978computing` on the decoupled 15D base-and-bias subsystem (computed in scaled coordinates, see {doc}`../foundations/mathematical_preliminaries`) simultaneously yields the exact body transition $\boldsymbol\Phi^{\mathrm L}_k = \exp(\mathbf A^{\mathrm L}\delta t)$ and exact integrated process noise $\mathbf Q^{\mathrm L}_k = \int_0^{\delta t} e^{\mathbf A^{\mathrm L}s}\mathbf Q_c e^{(\mathbf A^{\mathrm L})^\top s}\,\mathrm ds$:

$$
\exp\left(\begin{bmatrix} -\mathbf A^{\mathrm L} & \mathbf Q_c \\ \mathbf 0 & (\mathbf A^{\mathrm L})^\top \end{bmatrix}\delta t\right)
= \begin{bmatrix} \ast & \mathbf E_{12} \\ \mathbf 0 & \mathbf E_{22} \end{bmatrix},
\qquad
\boldsymbol\Phi^{\mathrm L}_k = \mathbf E_{22}^\top, \qquad \mathbf Q^{\mathrm L}_k = \mathbf E_{22}^\top\mathbf E_{12},
$$

with each active foot decoupling cleanly into $\boldsymbol\Gamma_0^\top$ in $\boldsymbol\Phi^{\mathrm L}_k$ and $s_{i,k}\sigma_c^2\delta t\,\mathbb I_3$ in $\mathbf Q^{\mathrm L}_k$ (exact because the foot slip density is isotropic). Mapping back to world coordinates with $\mathbf T_k$ at $\hat{\mathbf X}_k^+$ and $\mathbf T_{k+1}$ at $\hat{\mathbf X}_{k+1}^-$ gives:

$$
\boldsymbol\Phi_k = \mathbf T_{k+1}\,\boldsymbol\Phi^{\mathrm L}_k\,\mathbf T_k^{-1}, \qquad
\mathbf Q_k = \mathbf T_{k+1}\,\mathbf Q^{\mathrm L}_k\,\mathbf T_{k+1}^\top .
$$

Written out by blocks, $\boldsymbol\Phi_k$ has $\boldsymbol\Phi_g$ in its group columns and adjoint-mapped bias columns:

$$
\boldsymbol\Phi_k =
\begin{bmatrix}
\mathbb I_3 & \mathbf 0 & \mathbf 0 & \mathbf 0 & -{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Gamma_1 & \mathbf 0 \\
[\mathbf g]_\times\delta t & \mathbb I_3 & \mathbf 0 & \mathbf 0 & -[\hat{\mathbf v}_{b,k+1}^-]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Gamma_1 + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Psi_1 & -{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Gamma_1 \\
\tfrac12[\mathbf g]_\times\delta t^2 & \delta t\,\mathbb I_3 & \mathbb I_3 & \mathbf 0 & -[\hat{\mathbf p}_{b,k+1}^-]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Gamma_1 + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Psi_2 & -{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Gamma_2 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbb I_3 & -[\hat{\mathbf p}_{c_i}]_\times{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\boldsymbol\Gamma_1 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbb I_3 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbb I_3
\end{bmatrix},
$$

where $\boldsymbol\Psi_1, \boldsymbol\Psi_2$ integrate gyroscope-bias-induced body rotation on specific force (see {doc}`../reference/papers` for corrected closed-form signs vs. Hartley IJRR 2020):

$$
\boldsymbol\Psi_1 = \sum_{i,j \ge 0} \frac{\delta t^{\,i+j+2}}{(i+j+2)\,i!\,(j+1)!}\big[[\hat{\boldsymbol\omega}]_\times^i\hat{\mathbf a}\big]_\times[\hat{\boldsymbol\omega}]_\times^j,
\qquad
\boldsymbol\Psi_2 = \sum_{i,j \ge 0} \frac{\delta t^{\,i+j+3}}{(i+j+2)(i+j+3)\,i!\,(j+1)!}\big[[\hat{\boldsymbol\omega}]_\times^i\hat{\mathbf a}\big]_\times[\hat{\boldsymbol\omega}]_\times^j .
$$

:::{important}
**Why exact Van Loan $\mathbf Q_k$ is mandatory.**
Hartley's released code approximates $\mathbf Q_k \approx \boldsymbol\Phi_k\mathbf T_k\mathbf Q_c\mathbf T_k^\top\boldsymbol\Phi_k^\top\delta t$, which is **rank-deficient** (rank $12 + 3m$ instead of $15 + 3m$, unusable for MHE whitening) and overestimates integrated blocks by $2\times$–$4\times$. Both Hartley InEKF and Hartley InMHE here use the exact strictly positive-definite Van Loan integral $\mathbf Q^{\mathrm L}_k$.
:::

---

## 4. Relative Coordinates & the 30 m Working Frame

Right-invariant world errors couple attitude uncertainty into positions via the lever arm from the world origin ($\boldsymbol\xi_p \approx \hat{\mathbf p}_b - \mathbf p_b + [\mathbf p_b]_\times\boldsymbol\xi_R$). Over long walks, raw world-frame covariance loses positive definiteness around 10 km. `legged_estimation` applies two **exact linear coordinate transforms** that change no estimate beyond rounding:

1. **Relative foot coordinates $\mathbf P^{\mathrm r}$**: Replace each foot error $\boldsymbol\xi_{c_i}$ by $\boldsymbol\zeta_{c_i} = \boldsymbol\xi_{c_i} - \boldsymbol\xi_p$ via $\mathbf D$ (identity with $-\mathbb I_3$ in foot rows at position columns):

   $$
   \mathbf P^{\mathrm r} = \mathbf D\mathbf P\mathbf D^\top, \quad
   \boldsymbol\Phi^{\mathrm r}_k = \mathbf D\boldsymbol\Phi_k\mathbf D^{-1}, \quad
   \mathbf Q^{\mathrm r}_k = \mathbf D\mathbf Q_k\mathbf D^\top, \quad
   \mathbf H^{\mathrm r} = \mathbf H\mathbf D^{-1}, \quad
   \mathbf P^{\mathrm r-}_{k+1} = \boldsymbol\Phi^{\mathrm r}_k\mathbf P^{\mathrm r+}_k(\boldsymbol\Phi^{\mathrm r}_k)^\top + \mathbf Q^{\mathrm r}_k .
   $$

   In these coordinates, the position block column of $\boldsymbol\Phi^{\mathrm r}_k$ is **identically** the identity column (preventing unbounded position variance from leaking into other blocks through rounding), $\mathbf H^{\mathrm r}$ is simply $\mathbb I_3$ on each corrected foot block, and newly added feet gain an uncorrelated block! This preserves definiteness past $10^7\ \mathrm m$.

2. **30 m working frame**: Whenever $\lVert\hat{\mathbf p}_b\rVert > 30\ \mathrm m$, the state is translated back to the origin by $\mathbf G_{\mathbf t} = (\mathbb I, \mathbf 0, \mathbf t, \mathbf t, \dots, \mathbf t)$ with $\mathbf t = -\hat{\mathbf p}_b$ and the covariance mapped by $\operatorname{blockDiag}(\operatorname{Ad}_{\mathbf G_{\mathbf t}}, \mathbb I_6)$ (shifting only the attitude-to-position block by $[\mathbf t]_\times$ in relative coordinates). The accumulated origin offset is added back whenever estimates are reported in $\mathcal W$.

---

## 5. Constant-Jacobian Update, Marginalization & Augmentation

### Right-Invariant Observation & Correction

For each foot $i$ to be corrected at $t_k$, the kinematic measurement has right-invariant form $\mathbf Y_{i,k} = \mathbf X^{-1}\mathbf s_i + \mathbf V$, yielding the world-frame **innovation**:

$$
\mathbf z_{i,k} = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-\,\mathbf y_{i,k} - \big(\hat{\mathbf p}_{c_i,k}^- - \hat{\mathbf p}_{b,k}^-\big)
= \mathbf J_l(\boldsymbol\xi_R)\big(\boldsymbol\xi_p - \boldsymbol\xi_{c_i}\big) + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-\,\mathbf n_{y_i} .
$$

To first order, $\mathbf z_{i,k} \approx -\mathbf H_i\boldsymbol\xi + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\mathbf n_{y_i}$ with the **constant** Jacobian:

$$
\mathbf H_i = \big[\,\mathbf 0 \quad \mathbf 0 \quad -\mathbb I_3 \quad \cdots\ \mathbb I_3 \text{ (block of } \boldsymbol\xi_{c_i}\text{)} \cdots \quad \mathbf 0 \quad \mathbf 0\,\big]
\quad \Longleftrightarrow \quad
\mathbf H^{\mathrm r}_i = \big[\,\mathbf 0 \quad \mathbf 0 \quad \mathbf 0 \quad \cdots\ \mathbb I_3 \text{ (block of } \boldsymbol\zeta_{c_i}\text{)} \cdots \quad \mathbf 0 \quad \mathbf 0\,\big],
$$

and rotated stacked covariance $\bar{\mathbf N}_k = (\mathbb I \otimes {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-)\,\mathbf R_{\mathbf y,k}\,(\mathbb I \otimes {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-)^\top$. The update applies a **left multiplication** on $SE_{2+m}(3)$ and Joseph-form covariance update:

$$
\begin{aligned}
\mathbf S_k &= \mathbf H^{\mathrm r}_k\mathbf P^{\mathrm r-}_k(\mathbf H^{\mathrm r}_k)^\top + \bar{\mathbf N}_k, &
\mathbf K^{\mathrm r}_k &= \mathbf P^{\mathrm r-}_k(\mathbf H^{\mathrm r}_k)^\top\mathbf S_k^{-1}, &
(\boldsymbol\delta_\xi, \boldsymbol\delta_\zeta) &= \mathbf D^{-1}\mathbf K^{\mathrm r}_k\mathbf z_k, \\
\hat{\mathbf X}_k^+ &= \operatorname{Exp}(\boldsymbol\delta_\xi)\,\hat{\mathbf X}_k^-, &
\hat{\mathbf b}_k^+ &= \hat{\mathbf b}_k^- + \boldsymbol\delta_\zeta, &
\mathbf P^{\mathrm r+}_k &= (\mathbb I - \mathbf K^{\mathrm r}_k\mathbf H^{\mathrm r}_k)\mathbf P^{\mathrm r-}_k(\mathbb I - \mathbf K^{\mathrm r}_k\mathbf H^{\mathrm r}_k)^\top + \mathbf K^{\mathrm r}_k\bar{\mathbf N}_k(\mathbf K^{\mathrm r}_k)^\top .
\end{aligned}
$$

### Foot Removal & Augmentation

- **Lift-off (removal)**: Delete the lifted foot's column from $\hat{\mathbf X}$ and its 3 rows and columns from $\mathbf P^{\mathrm r}$ — the exact Gaussian marginal.
- **Touchdown (addition)**: After correction and removals, each touching-down foot is placed at the posterior base:

  $$
  \hat{\mathbf p}_{c_i} = \hat{\mathbf p}_{b,k}^+ + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\,\mathbf y_{i,k},
  \qquad
  \boldsymbol\xi_{c_i} \approx \boldsymbol\xi_p + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\mathbf n_{y_i}
  \iff
  \boldsymbol\zeta_{c_i} \approx {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\mathbf n_{y_i}.
  $$

  In world coordinates $\mathbf P \leftarrow \mathbf F_{\mathrm a}\mathbf P\mathbf F_{\mathrm a}^\top + \mathbf G_{\mathrm a}\mathbf R_{i,k}\mathbf G_{\mathrm a}^\top$; in relative coordinates $\mathbf P^{\mathrm r}$ simply appends the uncorrelated $3\times 3$ diagonal block ${}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\mathbf R_{i,k}({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+)^\top$! If a foot being added shares a joint chain with another foot corrected or added at the same step (correlating their $\mathbf n_y$), the filter refuses the step (whereas Hartley InMHE handles joint correlation natively).

---

## 6. Initial Prior & One-Step Algorithm

Hartley's initial prior covers only the 15D base and biases — mapped from Bloesch's diagonal $\mathbf P_{\mathrm{base}}$ via $\mathbf P_0 = \mathbf M_{15}\mathbf P_{\mathrm{base}}\mathbf M_{15}^\top$. At $t_0$ (no propagation), active contacts in $\mathcal C_0$ are augmented via $\mathbf y_{i,0}$ without a correction so $\mathbf y_0$ is used exactly once.

:::{admonition} Algorithm: Hartley InEKF Step ($t_k \to t_{k+1}$)
:class: note

1. **Predict mean**: Propagate $(\hat{\mathbf X}_k^+, \hat{\mathbf b}_k^+)$ with feet $\mathcal C'_k$ via exact ZOH $f_k$.
2. **Predict covariance**: Compute scaled Van Loan $(\boldsymbol\Phi^{\mathrm L}_k, \mathbf Q^{\mathrm L}_k)$ on base + biases and $(\boldsymbol\Gamma_0^\top, s_{i,k}\sigma_c^2\delta t\,\mathbb I_3)$ per active foot; map to $\boldsymbol\Phi^{\mathrm r}_k, \mathbf Q^{\mathrm r}_k$ and propagate $\mathbf P^{\mathrm r-}_{k+1}$.
3. **Classify contacts**: Partition every foot into *correct, keep, remove, add, defer, or none* from $(\mathcal C'_k, \mathcal C_{k+1}, \mathrm{fresh}_{k+1})$.
4. **Shared-joint guard**: Refuse step if any foot to add has kinematic noise correlated with another foot being corrected or added.
5. **Correct**: Stack innovations $\mathbf z$, solve $\mathbf K^{\mathrm r}$ via Cholesky of $\mathbf S$, apply left retraction $\operatorname{Exp}(\boldsymbol\delta_\xi)\hat{\mathbf X}^-$ and additive bias update, and update $\mathbf P^{\mathrm r+}$ in Joseph form.
6. **Remove**: Marginalize lifted-off feet from $\hat{\mathbf X}$ and $\mathbf P^{\mathrm r}$.
7. **Add**: Augment touching-down feet in leg order using posterior attitude and $\mathbf R_{i,k+1}$.
8. **Symmetrize & Recentre**: Symmetrize $\mathbf P^{\mathrm r}$, and translate working frame if $\lVert\hat{\mathbf p}_b\rVert > 30\ \mathrm m$.
:::
