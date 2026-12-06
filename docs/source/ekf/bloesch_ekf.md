# Bloesch Observability-Constrained EKF

This page derives Bloesch's observability-constrained extended Kalman filter {cite}`bloesch2012state` (`src/legged_estimation/estimators/bloesch_ekf.py`, `deploy/online_core/src/bloesch_ekf.cpp`). For shared notation, sensor models, GMO contact rules, and paper symbol correspondence, see {doc}`../foundations/mathematical_preliminaries`, {doc}`../foundations/contact_gmo`, and {doc}`../reference/papers`.

---

## 1. State & Right-Perturbation Error State

The state collects the base pose and velocity, **every** contact point of the robot (whether in stance or swing), and both IMU biases:

$$
\mathbf x_k = \big(\mathbf p_b,\ \mathbf v_b,\ {}^{\mathcal W}\mathbf R_{\mathcal B},\ \mathbf p_{c_1}, \dots, \mathbf p_{c_{n_c}},\ \mathbf b_a,\ \mathbf b_\omega\big)\big|_{t_k}.
$$

Storing footholds in $\mathcal W$ makes planted-foot dynamics trivial ($\dot{\mathbf p}_{c_i} \approx \mathbf 0$) and turns forward kinematics into a relative measurement between base and foothold states. Uncertainty is represented in the $(15 + 3n_c)$-dimensional **error state** (27D for a quadruped, 21D for a biped):

$$
\delta\mathbf x = \big(\delta\mathbf p_b,\ \delta\mathbf v_b,\ \delta\boldsymbol\theta,\ \delta\mathbf p_{c_1}, \dots, \delta\mathbf p_{c_{n_c}},\ \delta\mathbf b_a,\ \delta\mathbf b_\omega\big) \in \mathbb R^{15+3n_c}.
$$

Vector blocks use plain additive differences ($\mathbf p_b = \hat{\mathbf p}_b + \delta\mathbf p_b$), while attitude uses a **right perturbation** expressed in the body frame $\mathcal B$:

$$
{}^{\mathcal W}\mathbf R_{\mathcal B} = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\operatorname{Exp}(\delta\boldsymbol\theta).
$$

We write $\mathbf x = \hat{\mathbf x} \boxplus \delta\mathbf x$ for this composition and $\delta\mathbf x = \mathbf x \boxminus \hat{\mathbf x}$ for its inverse, whose attitude block is $\operatorname{Log}(({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B})^\top {}^{\mathcal W}\mathbf R_{\mathcal B})$.

:::{note}
**Equivalence to Bloesch (2012) JPL quaternion error.**
Bloesch et al. store the world-to-body rotation ${}^{\mathcal B}\mathbf R_{\mathcal W} = ({}^{\mathcal W}\mathbf R_{\mathcal B})^\top$ as a JPL quaternion perturbed on the left by $\delta\boldsymbol\phi$. A left error on ${}^{\mathcal B}\mathbf R_{\mathcal W}$ is identically a right error on ${}^{\mathcal W}\mathbf R_{\mathcal B}$: $\delta\boldsymbol\theta = \delta\boldsymbol\phi$ with the same sign and identical covariance.
:::

---

## 2. Mean Propagation

Between samples $t_k$ and $t_{k+1}$, the scaled IMU reading is held constant ({doc}`../foundations/mathematical_preliminaries`) and attitude change within the step is neglected when integrating position, velocity, and foot slip. With bias-corrected inputs ${}^{\mathcal B}\hat{\mathbf a}_k = {}^{\mathcal B}\tilde{\mathbf a}_k - \hat{\mathbf b}_{a,k}^+$ and ${}^{\mathcal B}\hat{\boldsymbol\omega}_k = {}^{\mathcal B}\tilde{\boldsymbol\omega}_k - \hat{\mathbf b}_{\omega,k}^+$:

$$
\begin{aligned}
\hat{\mathbf p}_{b,k+1}^- &= \hat{\mathbf p}_{b,k}^+ + \delta t\,\hat{\mathbf v}_{b,k}^+ + \tfrac12\delta t^2\big({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\,{}^{\mathcal B}\hat{\mathbf a}_k + \mathbf g\big), \\
\hat{\mathbf v}_{b,k+1}^- &= \hat{\mathbf v}_{b,k}^+ + \delta t\,\big({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\,{}^{\mathcal B}\hat{\mathbf a}_k + \mathbf g\big), \\
{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_{k+1}}^- &= {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+\,\operatorname{Exp}\big({}^{\mathcal B}\hat{\boldsymbol\omega}_k\,\delta t\big), \\
\hat{\mathbf p}_{c_i,k+1}^- &= \hat{\mathbf p}_{c_i,k}^+, \qquad \hat{\mathbf b}_{a,k+1}^- = \hat{\mathbf b}_{a,k}^+, \qquad \hat{\mathbf b}_{\omega,k+1}^- = \hat{\mathbf b}_{\omega,k}^+ .
\end{aligned}
$$

We denote this discrete map by $\hat{\mathbf x}_{k+1}^- = \mathbf f(\hat{\mathbf x}_k^+)$. It defines the model itself: $\mathbf F_k$ and $\mathbf Q_k$ below are exact for $\mathbf f$, not for continuous-rotation integration (which belongs to Hartley's model).

---

## 3. Error Dynamics, Discrete Transition $\mathbf F_k$ & Process Noise $\mathbf Q_k$

### Continuous Error Dynamics

Substituting $\mathbf x = \hat{\mathbf x} \boxplus \delta\mathbf x$ into the continuous SDE to first order gives $\delta\dot{\mathbf x} = \mathbf A\,\delta\mathbf x + \mathbf G\,\mathbf n$:

$$
\begin{aligned}
\delta\dot{\mathbf p}_b &= \delta\mathbf v_b, \\
\delta\dot{\mathbf v}_b &= -{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,[{}^{\mathcal B}\hat{\mathbf a}]_\times\,\delta\boldsymbol\theta - {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\delta\mathbf b_a - {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\mathbf n_a, \\
\delta\dot{\boldsymbol\theta} &= -[{}^{\mathcal B}\hat{\boldsymbol\omega}]_\times\,\delta\boldsymbol\theta - \delta\mathbf b_\omega - \mathbf n_\omega, \\
\delta\dot{\mathbf p}_{c_i} &= {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\,\mathbf n_{c_i}, \qquad \delta\dot{\mathbf b}_a = \mathbf n_{b_a}, \qquad \delta\dot{\mathbf b}_\omega = \mathbf n_{b_\omega},
\end{aligned}
$$

with continuous noise spectral density $\mathbf Q_c = \operatorname{blockDiag}(\boldsymbol\Sigma_a,\ \sigma_\omega^2\mathbb I_3,\ \boldsymbol\Sigma_{c_1}, \dots, \boldsymbol\Sigma_{c_{n_c}},\ \sigma_{b_a}^2\mathbb I_3,\ \sigma_{b_\omega}^2\mathbb I_3)$.

::::{dropdown} Derivation of velocity and attitude error rows
- **Velocity**: Expanding ${}^{\mathcal W}\mathbf R_{\mathcal B} \approx {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}(\mathbb I + [\delta\boldsymbol\theta]_\times)$ and $\mathbf b_a = \hat{\mathbf b}_a + \delta\mathbf b_a$ gives $\dot{\mathbf v}_b \approx {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}{}^{\mathcal B}\hat{\mathbf a} + \mathbf g + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}[\delta\boldsymbol\theta]_\times{}^{\mathcal B}\hat{\mathbf a} - {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\delta\mathbf b_a - {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\mathbf n_a$. Using $[\delta\boldsymbol\theta]_\times\hat{\mathbf a} = -[\hat{\mathbf a}]_\times\delta\boldsymbol\theta$ and subtracting $\dot{\hat{\mathbf v}}_b$ yields the second row.
- **Attitude**: Let $\mathbf E = \operatorname{Exp}(\delta\boldsymbol\theta) = ({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B})^\top{}^{\mathcal W}\mathbf R_{\mathcal B}$. Differentiating gives $\dot{\mathbf E} = \mathbf E[{}^{\mathcal B}\boldsymbol\omega]_\times - [{}^{\mathcal B}\hat{\boldsymbol\omega}]_\times\mathbf E$. Expanding $\mathbf E \approx \mathbb I + [\delta\boldsymbol\theta]_\times$ and applying $[\mathbf a]_\times[\mathbf b]_\times - [\mathbf b]_\times[\mathbf a]_\times = [\mathbf a \times \mathbf b]_\times$ yields $[\delta\dot{\boldsymbol\theta}]_\times = [{}^{\mathcal B}\boldsymbol\omega - {}^{\mathcal B}\hat{\boldsymbol\omega}]_\times + [\delta\boldsymbol\theta \times {}^{\mathcal B}\hat{\boldsymbol\omega}]_\times$, where ${}^{\mathcal B}\boldsymbol\omega - {}^{\mathcal B}\hat{\boldsymbol\omega} = -\delta\mathbf b_\omega - \mathbf n_\omega$.
::::

### Exact Discrete Transition $\mathbf F_k$

The exact Jacobian of $\mathbf f$ with respect to $\delta\mathbf x_k$ (written at a generic evaluation point; Section 6 specifies the OC-EKF first-estimate evaluation points $\mathbf x_k^*$ and virtual inputs) is:

$$
\mathbf F_k =
\begin{bmatrix}
\mathbb I_3 & \delta t\,\mathbb I_3 & -\tfrac12\delta t^2\,{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}[{}^{\mathcal B}\hat{\mathbf a}_k]_\times & \mathbf 0 & -\tfrac12\delta t^2\,{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k} & \mathbf 0 \\
\mathbf 0 & \mathbb I_3 & -\delta t\,{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}[{}^{\mathcal B}\hat{\mathbf a}_k]_\times & \mathbf 0 & -\delta t\,{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k} & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \boldsymbol\Gamma_0^\top & \mathbf 0 & \mathbf 0 & -\boldsymbol\Gamma_1^\top \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbb I_{3n_c} & \mathbf 0 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbb I_3 & \mathbf 0 \\
\mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbf 0 & \mathbb I_3
\end{bmatrix},
$$

where $\boldsymbol\Gamma_n = \boldsymbol\Gamma_n({}^{\mathcal B}\hat{\boldsymbol\omega}_k, \delta t)$, so $\boldsymbol\Gamma_0^\top = \operatorname{Exp}(-{}^{\mathcal B}\hat{\boldsymbol\omega}_k\delta t)$ and $\boldsymbol\Gamma_1^\top = \delta t\,\mathbf J_r({}^{\mathcal B}\hat{\boldsymbol\omega}_k\delta t)$.

::::{dropdown} Derivation of the rows of $\mathbf F_k$
- **Attitude**: With $\boldsymbol\phi = {}^{\mathcal B}\hat{\boldsymbol\omega}\delta t$,

  $$
  {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\operatorname{Exp}(\delta\boldsymbol\theta)\operatorname{Exp}(\boldsymbol\phi - \delta t\,\delta\mathbf b_\omega) \approx {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\operatorname{Exp}(\boldsymbol\phi)\operatorname{Exp}(\operatorname{Exp}(-\boldsymbol\phi)\delta\boldsymbol\theta)\operatorname{Exp}(-\delta t\,\mathbf J_r(\boldsymbol\phi)\delta\mathbf b_\omega),
  $$

  giving $\delta\boldsymbol\theta_{k+1} = \boldsymbol\Gamma_0^\top\delta\boldsymbol\theta_k - \boldsymbol\Gamma_1^\top\delta\mathbf b_\omega$.
- **Position & velocity**: Perturbing ${}^{\mathcal W}\mathbf R_{\mathcal B}({}^{\mathcal B}\tilde{\mathbf a} - \mathbf b_a) \approx {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}{}^{\mathcal B}\hat{\mathbf a} - {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}[{}^{\mathcal B}\hat{\mathbf a}]_\times\delta\boldsymbol\theta - {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B}\delta\mathbf b_a$ multiplies by $\delta t$ in velocity and $\tfrac12\delta t^2$ in position.
::::

### Body-Frame Process Noise $\mathbf Q_k$ & Covariance Propagation

Discrete process noise is assembled in body coordinates $\mathcal B_k$ (independent of attitude). The upper-triangular blocks of symmetric $\mathbf Q_{\mathcal B,k}$ are:

| Block | Value |
| :--- | :--- |
| $\mathbf p_b\,\mathbf p_b$ | $\tfrac13\delta t^3\boldsymbol\Sigma_a + \tfrac1{20}\delta t^5\sigma_{b_a}^2\,\mathbb I_3$ |
| $\mathbf p_b\,\mathbf v_b$ | $\tfrac12\delta t^2\boldsymbol\Sigma_a + \tfrac18\delta t^4\sigma_{b_a}^2\,\mathbb I_3$ |
| $\mathbf v_b\,\mathbf v_b$ | $\delta t\,\boldsymbol\Sigma_a + \tfrac13\delta t^3\sigma_{b_a}^2\,\mathbb I_3$ |
| $\mathbf p_b\,\mathbf b_a$ | $-\tfrac16\delta t^3\sigma_{b_a}^2\,\mathbb I_3$ |
| $\mathbf v_b\,\mathbf b_a$ | $-\tfrac12\delta t^2\sigma_{b_a}^2\,\mathbb I_3$ |
| $\boldsymbol\theta\,\boldsymbol\theta$ | $\delta t\,\sigma_\omega^2\,\mathbb I_3 + \sigma_{b_\omega}^2\big(\boldsymbol\Gamma_3 + \boldsymbol\Gamma_3^\top\big)$ |
| $\boldsymbol\theta\,\mathbf b_\omega$ | $-\sigma_{b_\omega}^2\,\boldsymbol\Gamma_2^\top$ |
| $\mathbf p_{c_i}\mathbf p_{c_i}$ | $\delta t\,\boldsymbol\Sigma_{c_i,k}$ |
| $\mathbf b_a\,\mathbf b_a$ | $\delta t\,\sigma_{b_a}^2\,\mathbb I_3$ |
| $\mathbf b_\omega\,\mathbf b_\omega$ | $\delta t\,\sigma_{b_\omega}^2\,\mathbb I_3$ |

Every unlisted block is zero. Rotating position, velocity, and foot blocks into $\mathcal W$ at the posterior attitude $\hat{\mathbf R} = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^+$ yields:

$$
\mathbf Q_k = \boldsymbol\Pi_k\,\mathbf Q_{\mathcal B,k}\,\boldsymbol\Pi_k^\top, \qquad
\boldsymbol\Pi_k = \operatorname{blockDiag}\big(\hat{\mathbf R},\ \hat{\mathbf R},\ \mathbb I_3,\ \hat{\mathbf R}, \dots, \hat{\mathbf R},\ \mathbb I_3,\ \mathbb I_3\big),
\qquad
\mathbf P_{k+1}^- = \mathbf F_k^*\,\mathbf P_k^+\,(\mathbf F_k^*)^\top + \mathbf Q_k .
$$

Because position and velocity use the start-of-step attitude, the closed form remains **exact** for a diagonal body-frame accelerometer density $\boldsymbol\Sigma_a$, while gyroscope densities stay isotropic so $\boldsymbol\Gamma_0$ factors out of the attitude integrals. Crucially, $\mathbf Q_k$ is linear in the scalar/diagonal variance parameters for fixed bias and attitude.

::::{dropdown} Derivation of the $\mathbf Q_{\mathcal B,k}$ blocks
- **Position, velocity & accelerometer bias**: Over $[0, \delta t]$ in $\mathcal B_k$,

  $$
  \mathbf w_v = -\int_0^{\delta t}\mathbf n_a\,\mathrm d\tau - \int_0^{\delta t}(\delta t-\tau)\mathbf n_{b_a}\,\mathrm d\tau,\qquad \mathbf w_p = -\int_0^{\delta t}(\delta t-\tau)\mathbf n_a\,\mathrm d\tau - \tfrac12\int_0^{\delta t}(\delta t-\tau)^2\mathbf n_{b_a}\,\mathrm d\tau,\qquad \mathbf w_{b_a} = \int_0^{\delta t}\mathbf n_{b_a}\,\mathrm d\tau.
  $$

  Evaluating $\mathrm E[\mathbf w_a \mathbf w_b^\top]$ using white-noise correlation $\boldsymbol\Sigma\,\delta(\tau-\tau')$ yields all $(p, v, b_a)$ blocks directly; the $(p, v)$ correlation coefficient is $\sqrt3/2$ per axis.
- **Attitude & gyro bias**: Solving $\delta\dot{\boldsymbol\theta} = -[\hat{\boldsymbol\omega}]_\times\delta\boldsymbol\theta - \delta\mathbf b_\omega - \mathbf n_\omega$ gives $\mathbf w_\theta = -\int_0^{\delta t}\boldsymbol\Gamma_0(\delta t-\tau)^\top\mathbf n_\omega\,\mathrm d\tau - \int_0^{\delta t}\boldsymbol\Gamma_1(\delta t-\tau)^\top\mathbf n_{b_\omega}\,\mathrm d\tau$. Using $e^{-[\hat{\boldsymbol\omega}]_\times u}\boldsymbol\Gamma_1(u) = \boldsymbol\Gamma_1(u)^\top$, one finds $\tfrac{\mathrm d}{\mathrm du}(\boldsymbol\Gamma_2^\top + \boldsymbol\Gamma_2) = \boldsymbol\Gamma_1^\top\boldsymbol\Gamma_1$, whose integral over $[0, \delta t]$ is $\boldsymbol\Gamma_3 + \boldsymbol\Gamma_3^\top$. Cross-covariance with $\mathbf w_{b_\omega}$ is $-\sigma_{b_\omega}^2\int_0^{\delta t}\boldsymbol\Gamma_1(u)^\top\mathrm du = -\sigma_{b_\omega}^2\boldsymbol\Gamma_2^\top$.
::::

---

## 4. Measurement Update

At step $t_k$, the filter stacks all contacts satisfying $\mathrm{use}_{i,k} = \neg(\mathrm{stale}_k \wedge i \in \mathcal C_k)$ in leg order (swing feet are measured every sample; stance feet are skipped on repeated joint packets). If no contact is selected, no update is performed.

### Innovation & Measurement Jacobian

$$
\boldsymbol\nu_k = \mathbf y_k - \mathbf h(\hat{\mathbf x}_k^-), \qquad
\mathbf h_i(\mathbf x) = ({}^{\mathcal W}\mathbf R_{\mathcal B})^\top(\mathbf p_{c_i} - \mathbf p_b).
$$

Perturbing to first order with ${}^{\mathcal B}\hat{\mathbf r}_{b,c_i} = ({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B})^\top(\hat{\mathbf p}_{c_i} - \hat{\mathbf p}_b)$ gives foot $i$'s block row of $\mathbf H_k$:

$$
\mathbf H_{i,k} = \Big[\,-({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-)^\top \quad \mathbf 0 \quad \big[{}^{\mathcal B}\hat{\mathbf r}_{b,c_i}\big]_\times \quad \cdots \ ({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-)^\top \text{ (block of } \mathbf p_{c_i}\text{)} \cdots \quad \mathbf 0 \quad \mathbf 0\,\Big].
$$

### Gain, Injection & Joseph Covariance Update

Using the stacked measurement covariance $\mathbf R_{\mathbf y,k}$ ({doc}`../foundations/mathematical_preliminaries`) and OC-EKF Jacobian $\mathbf H_k^*$ (Section 6):

$$
\begin{aligned}
\mathbf S_k &= \mathbf H_k^*\mathbf P_k^-(\mathbf H_k^*)^\top + \mathbf R_{\mathbf y,k}, &
\mathbf K_k &= \mathbf P_k^-(\mathbf H_k^*)^\top\mathbf S_k^{-1}, \\
\hat{\mathbf x}_k^+ &= \hat{\mathbf x}_k^- \boxplus \mathbf K_k\boldsymbol\nu_k, &
\mathbf P_k^+ &= (\mathbb I - \mathbf K_k\mathbf H_k^*)\,\mathbf P_k^-\,(\mathbb I - \mathbf K_k\mathbf H_k^*)^\top + \mathbf K_k\mathbf R_{\mathbf y,k}\mathbf K_k^\top ,
\end{aligned}
$$

with $\mathbf S_k$ checked by Cholesky factorization (solving linearly rather than inverting) and $\mathbf P_k^+ \leftarrow \tfrac12(\mathbf P_k^+ + (\mathbf P_k^+)^\top)$. Following Bloesch (2012), no covariance tangent-space reset by $\mathbf J_r(\delta\hat{\boldsymbol\theta}_k)$ is applied after injection.

---

## 5. Contact Switching & Finite Swing Density Bound

Contact enters Bloesch's model strictly through each interval's diagonal slip density:

$$
\boldsymbol\Sigma_{c_i,k} =
\begin{cases}
s_{i,k}\,\boldsymbol\Sigma_c^{\mathrm{st}}, & i \in \mathcal C_k \cap \mathcal C_{k+1}, \\
\boldsymbol\Sigma_c^{\mathrm{sw}}, & \text{otherwise.}
\end{cases}
$$

A swing interval always uses $\boldsymbol\Sigma_c^{\mathrm{sw}}$ regardless of $s_{i,k}$ (the scaled stance density is capped at $10^3\,\boldsymbol\Sigma_c^{\mathrm{st}}$, far too tight for a swinging foot).

**Why swing feet do not bias the base.** In the limit $\boldsymbol\Sigma_c^{\mathrm{sw}} \to \infty$, a swing foot appears only in its own kinematic measurement whose foot block $({}^{\mathcal W}\mathbf R_{\mathcal B})^\top$ is invertible; the Kalman gain onto every other state vanishes, and at touchdown the ordinary Kalman update automatically reproduces the exact correlated foothold placement $\hat{\mathbf p}_{c_i}^+ \approx \hat{\mathbf p}_{b,l}^+ + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_l}^+\mathbf y_{i,l}$ with cross-covariance $\mathbf P_{c_i o}^+ = -{}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_l}^-\mathbf H_{i,o}\mathbf P_{oo}^+$.

With a **finite** swing density, consecutive swing positions remain weakly coupled, creating a small drag bias bounded to first order by

$$
\left(\int_{\text{swing}} \mathbf v_c^\top (\boldsymbol\Sigma_c^{\mathrm{sw}})^{-1}\mathbf v_c\,\mathrm dt\right)^{1/2} \quad \text{posterior standard deviations per swing.}
$$

Thus every axis $a$ (including vertical!) requires $\sigma_{\mathrm{sw},a}^2 \gg \int_{\text{swing}} v_{c,a}^2\,\mathrm dt \approx 1.5\,L_a^2/T_{\mathrm{sw}}$. For a $0.3\ \mathrm m$ step in $0.2\ \mathrm s$ ($\approx 0.7\ \mathrm{m^2/s}$), B1's swing density of $\sim 10^3\ \mathrm{m^2/s}$ holds this bias below $0.03\sigma$ per swing.

---

## 6. Observability-Constrained Linearization

To eliminate spurious yaw observability ({doc}`index`), Bloesch's filter evaluates $\mathbf F_k^*$ and $\mathbf H_k^*$ along a single chain of **first-estimate linearization points** $\mathbf x_k^*$:

$$
\mathbf p_{b,k}^* = \hat{\mathbf p}_{b,k}^-, \quad \mathbf v_{b,k}^* = \hat{\mathbf v}_{b,k}^-, \quad
{}^{\mathcal W}\mathbf R_{\mathcal B_k}^* = {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_k}^-, \qquad
\mathbf p_{c_i,k}^* =
\begin{cases}
\hat{\mathbf p}_{c_i,l_i}^-, & i \in \mathcal C_{k-1} \cap \mathcal C_k, \\
\hat{\mathbf p}_{c_i,k}^-, & \text{otherwise,}
\end{cases}
$$

where $l_i$ is the first sample of foot $i$'s current stance (first interval with $i \in \mathcal C_{l_i} \cap \mathcal C_{l_i+1}$), using its prior before that sample's update. (Unlike Bloesch 2012, which freezes the foothold through swing as well, feet not in stance are evaluated at their current prior here because swing feet are measured every sample.)

Because consecutive priors do not obey the noiseless propagation with measured IMU inputs, $\mathbf F_k^*$ replaces measured inputs with the **virtual inputs** that map $\mathbf x_k^*$ exactly onto $\mathbf x_{k+1}^*$:

$$
\begin{aligned}
{}^{\mathcal B}\mathbf a_{k,1}^* &= ({}^{\mathcal W}\mathbf R_{\mathcal B_k}^*)^\top\Big(\frac{\mathbf p_{b,k+1}^* - \mathbf p_{b,k}^* - \delta t\,\mathbf v_{b,k}^*}{\tfrac12\delta t^2} - \mathbf g\Big), \\
{}^{\mathcal B}\mathbf a_{k,2}^* &= ({}^{\mathcal W}\mathbf R_{\mathcal B_k}^*)^\top\Big(\frac{\mathbf v_{b,k+1}^* - \mathbf v_{b,k}^*}{\delta t} - \mathbf g\Big), \\
{}^{\mathcal B}\boldsymbol\omega_k^* &= \frac{1}{\delta t}\operatorname{Log}\big(({}^{\mathcal W}\mathbf R_{\mathcal B_k}^*)^\top\,{}^{\mathcal W}\mathbf R_{\mathcal B_{k+1}}^*\big).
\end{aligned}
$$

Here ${}^{\mathcal B}\mathbf a_{k,1}^*$ enters the position row of $\mathbf F_k^*$, ${}^{\mathcal B}\mathbf a_{k,2}^*$ enters the velocity row, and $\boldsymbol\Gamma_n({}^{\mathcal B}\boldsymbol\omega_k^*, \delta t)$ enters the attitude row. Only the Jacobians $\mathbf F_k^*$ and $\mathbf H_k^*$ change; mean propagation, innovation, and $\mathbf Q_k$ still use the true posterior and measured IMU readings. (See {doc}`../reference/papers` for two misprints corrected from Bloesch 2012 Eqs. 73, 77–79.)

::::{dropdown} Proof that $\mathbf H_k^*\mathbf U(\mathbf x_k^*) = \mathbf 0$ and $\mathbf F_k^*\mathbf U(\mathbf x_k^*) = \mathbf U(\mathbf x_{k+1}^*)$
Let $\mathbf p_k, \mathbf v_k, \mathbf R_k, \mathbf p_{c_i,k}$ be the components of $\mathbf x_k^*$, and $\mathbf a_1, \mathbf a_2, \boldsymbol\omega$ the virtual inputs.
- **Measurement**: Translations cancel immediately ($-\mathbf R_k^\top + \mathbf R_k^\top = \mathbf 0$). On the yaw column, with $\mathbf r_i = \mathbf R_k^\top(\mathbf p_{c_i,k} - \mathbf p_k)$:

  $$
  -\mathbf R_k^\top(\mathbf e_z \times \mathbf p_k) + [\mathbf r_i]_\times \mathbf R_k^\top \mathbf e_z + \mathbf R_k^\top(\mathbf e_z \times \mathbf p_{c_i,k}) = (\mathbf R_k^\top\mathbf e_z)\times \mathbf r_i + \mathbf r_i \times (\mathbf R_k^\top\mathbf e_z) = \mathbf 0.
  $$

- **Transition**: Translations are preserved directly. On the yaw column, the position row gives

  $$
  \mathbf e_z \times \mathbf p_k + \delta t\,\mathbf e_z \times \mathbf v_k - \tfrac12\delta t^2\mathbf R_k[\mathbf a_1]_\times\mathbf R_k^\top\mathbf e_z = \mathbf e_z \times \big(\mathbf p_k + \delta t\,\mathbf v_k + \tfrac12\delta t^2\mathbf R_k\mathbf a_1\big) = \mathbf e_z \times \mathbf p_{k+1},
  $$

  since $\mathbf e_z \times \mathbf g = \mathbf 0$. Similarly velocity gives $\mathbf e_z \times \mathbf v_{k+1}$, and attitude gives $\boldsymbol\Gamma_0^\top\mathbf R_k^\top\mathbf e_z = (\mathbf R_k\boldsymbol\Gamma_0)^\top\mathbf e_z = \mathbf R_{k+1}^\top\mathbf e_z$. Stance feet have $\mathbf p_{c_i,k}^* = \mathbf p_{c_i,k+1}^*$, preserving their yaw rows identically.
::::

---

## 7. Initial Prior & One-Step Algorithm

### Initial Prior ("Prior Without $\mathbf y_0$")

To avoid double-counting the first kinematic reading $\mathbf y_0$, the initial prior places each foot mean at $\hat{\mathbf p}_{c_i,0} = \hat{\mathbf p}_{b,0} + {}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_0}\mathbf y_{i,0}$ with an uninformative uncorrelated foot variance:

$$
\sigma_{c,0}^2 = \max\!\Big(\sigma_{\mathrm{foot}}^2,\ \kappa\,\max_i\lVert\mathbf y_{i,0}\rVert^2\,\max_j\sigma_{\theta_j}^2\Big),
$$

with $\sigma_{\mathrm{foot}}^2 = 1.0\ \mathrm{m^2}$ and $\kappa = 100$ on B1 and G1, while base and biases take $\mathbf P_{\mathrm{base}}$. The update at $t_0$ then has zero innovation and establishes the exact base–foot cross-covariances using $\mathbf y_0$ once.

### One Step of Bloesch's OC-EKF ($t_k \to t_{k+1}$)

:::{admonition} Algorithm: Bloesch OC-EKF Step
:class: note

1. **Contacts**: Set $\boldsymbol\Sigma_{c_i,k} = s_{i,k}\boldsymbol\Sigma_c^{\mathrm{st}}$ if $i \in \mathcal C_k \cap \mathcal C_{k+1}$, else $\boldsymbol\Sigma_c^{\mathrm{sw}}$.
2. **Predict mean**: $\hat{\mathbf x}_{k+1}^- = \mathbf f(\hat{\mathbf x}_k^+)$ using the scaled IMU reading held over interval $k$.
3. **Predict covariance**: Build $\mathbf Q_k = \boldsymbol\Pi_k\mathbf Q_{\mathcal B,k}\boldsymbol\Pi_k^\top$ at $\hat{\mathbf x}_k^+$; compute virtual inputs $(\mathbf a_{k,1}^*, \mathbf a_{k,2}^*, \boldsymbol\omega_k^*)$ carrying $\mathbf x_k^*$ to $\hat{\mathbf x}_{k+1}^-$; freeze $\mathbf p_{c_i}^* = \hat{\mathbf p}_{c_i,k}^-$ for any foot entering stance at $t_k$; compute $\mathbf P_{k+1}^- = \mathbf F_k^*\mathbf P_k^+(\mathbf F_k^*)^\top + \mathbf Q_k$.
4. **Select measurements**: Gather feet with $\mathrm{use}_{i,k+1} = \neg(\mathrm{stale}_{k+1} \wedge i \in \mathcal C_{k+1})$ and assemble $\mathbf y_{k+1}$, $\mathbf J_{k+1}$, and stacked $\mathbf R_{\mathbf y,k+1}$. If empty, end step.
5. **Correct**: Compute innovation $\boldsymbol\nu_{k+1}$ at $\hat{\mathbf x}_{k+1}^-$ and $\mathbf H_{k+1}^*$ at $\mathbf x_{k+1}^*$ (stance feet at frozen $\mathbf p_{c_i}^*$, others at prior); Cholesky-check $\mathbf S_{k+1}$, solve $\mathbf K_{k+1}$, and inject $\hat{\mathbf x}_{k+1}^+ = \hat{\mathbf x}_{k+1}^- \boxplus \mathbf K_{k+1}\boldsymbol\nu_{k+1}$.
6. **Covariance**: Compute Joseph form $\mathbf P_{k+1}^+$ and symmetrize.
:::
