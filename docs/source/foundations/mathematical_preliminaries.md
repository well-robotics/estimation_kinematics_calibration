# Mathematical Preliminaries & Sensor Models

Every estimator in `legged_estimation` — both Kalman filters ({doc}`../ekf/index`) and both moving horizon estimators ({doc}`../mhe/index`) — shares the same coordinate frames, Lie-group primitives, sensor models, continuous-time physics, and still-window startup procedure. This page collects these shared foundations in one place so that the filter and MHE pages can focus purely on inference.

---

## 1. Coordinate Frames & Notation

The estimators operate in two frames:

- **World frame $\mathcal W$**: fixed to the ground with $z$ pointing up, $\mathbf e_z = [0, 0, 1]^\top$, gravity $\mathbf g = [0, 0, -9.81]^\top\,\mathrm{m/s^2}$, and unit downward gravity direction $\hat{\mathbf g} = \mathbf g / \lVert\mathbf g\rVert = -\mathbf e_z$.
- **Body frame $\mathcal B$**: identical to the IMU frame — its origin is the accelerometer's measuring point and its axes are the IMU axes; no reading is rotated into another frame. $\mathcal B_k$ denotes the body frame at timestamp $t_k$.

A left superscript names the frame a vector is expressed in, so ${}^{\mathcal B}\mathbf a$ is written in body coordinates. Without a superscript, positions and velocities ($\mathbf p_b$, $\mathbf v_b$, $\mathbf p_{c_i}$, $\mathbf r_{b,c_i}$, $\mathbf g$) are in $\mathcal W$, and biases and kinematic measurements are in $\mathcal B$. A tilde marks a measurement, a hat an estimate (with ${}^{\mathcal B}\hat{\mathbf a}$ and ${}^{\mathcal B}\hat{\boldsymbol\omega}$ the bias-corrected IMU readings), superscripts $-$ and $+$ the prior and posterior at a step, and a star ($\star$ or $*$) a solution or linearization point.

A rotation matrix carries two frame indices. ${}^{\mathcal W}\mathbf R_{\mathcal B} \in SO(3)$ maps body coordinates to world coordinates:

$$
{}^{\mathcal W}\mathbf v = {}^{\mathcal W}\mathbf R_{\mathcal B}\,{}^{\mathcal B}\mathbf v, \qquad
{}^{\mathcal B}\mathbf R_{\mathcal W} = ({}^{\mathcal W}\mathbf R_{\mathcal B})^\top .
$$

A bold $\mathbf R$ without frame indices (e.g., $\mathbf R_{i,k}$ or $\mathbf R_{\mathbf y,k}$) always denotes a measurement-noise covariance, never a rotation. Sans-serif $\mathsf R$ and $\mathsf T$ denote upper-triangular QR factors. Bold $\mathbf q$ always denotes the full vector of robot joint angles. The robot has $n_c$ point contacts (feet) indexed by $i \in \{1, \dots, n_c\}$; Hartley's state holds $m \le n_c$ active contacts at a time.

### Master Symbol Table

| Symbol | Meaning |
| :--- | :--- |
| $\mathcal W$, $\mathcal B$, $\mathcal B_k$ | World frame ($z$ up), body = IMU frame, body frame at $t_k$ |
| ${}^{\mathcal W}\mathbf R_{\mathcal B} \in SO(3)$ | Base attitude mapping body coordinates to world coordinates |
| $\mathbf p_b$, $\mathbf v_b$ | IMU origin position and velocity in $\mathcal W$ |
| $n_c$, $\mathbf p_{c_i}$ | Total number of point contacts; world position of contact $i \in \{1,\dots,n_c\}$ |
| $\mathbf r_{b,c_i} = \mathbf p_{c_i} - \mathbf p_b$ | Foot $i$ relative to base in $\mathcal W$; ${}^{\mathcal B}\mathbf r_{b,c_i}$ in $\mathcal B$ |
| $\mathbf b_a$, $\mathbf b_\omega$; $\mathbf b$ | Accelerometer and gyroscope biases in $\mathcal B$; Hartley bias vector $\mathbf b = (\mathbf b_\omega, \mathbf b_a)$ |
| ${}^{\mathcal B}\tilde{\mathbf a}_k$, ${}^{\mathcal B}\tilde{\boldsymbol\omega}_k$ | Scaled specific force and angular rate held over interval $[t_k, t_{k+1})$ |
| ${}^{\mathcal B}\hat{\mathbf a}_k$, ${}^{\mathcal B}\hat{\boldsymbol\omega}_k$ | Bias-corrected readings: ${}^{\mathcal B}\tilde{\mathbf a}_k - \hat{\mathbf b}_{a,k}$ and ${}^{\mathcal B}\tilde{\boldsymbol\omega}_k - \hat{\mathbf b}_{\omega,k}$ |
| $\mathbf g$, $\hat{\mathbf g}$, $\mathbf e_z$ | Gravity $[0, 0, -9.81]^\top\,\mathrm{m/s^2}$, unit downward $\hat{\mathbf g}$, unit upward $\mathbf e_z = -\hat{\mathbf g}$ |
| $\mathbf q$, $\tilde{\mathbf q}_k$ | Robot joint angles and encoder measurement at $t_k$ |
| $\mathbf y_{i,k}$, $\mathbf J_{i,k}$ | Contact $i$ position in $\mathcal B$ from forward kinematics at $\tilde{\mathbf q}_k$; Jacobian $\partial\mathbf y_i/\partial\mathbf q$ |
| $\mathbf R_{i,k}$, $\mathbf R_{\mathbf y,k}$ | Per-contact and stacked kinematic measurement covariance |
| $\mathcal C_k$, $p_{i,k}$, $s_{i,k}$ | Contact set flagged by GMO at $t_k$; contact probability; interval stance slip scale |
| $\mathrm{stale}_k$, $\mathrm{fresh}_k$ | Joint sample repeats previous sample identically; $\mathrm{fresh}_k = \neg\,\mathrm{stale}_k$ |
| $\mathcal C'_k$, $m$ | Active contacts in Hartley's state after step $t_k$; their count |
| $\delta t$ | Nominal controller/IMU cycle $t_{k+1} - t_k$ |
| $[\cdot]_\times$, $(\cdot)^\vee$ | Skew-symmetric cross-product matrix ($[\mathbf a]_\times\mathbf b = \mathbf a \times \mathbf b$) and its inverse |
| $\operatorname{Exp}$, $\operatorname{Log}$, $\mathbf J_l$, $\mathbf J_r$ | Exponential/logarithm and left/right Jacobians of $SO(3)$ and $SE_{2+m}(3)$ |
| $\boldsymbol\Gamma_n(\boldsymbol\omega, \delta t)$ | Integrated rotation matrices ($n = 0, 1, 2, 3$) |
| $\boldsymbol\Sigma_a$, $\sigma_\omega^2$, $\sigma_{b_a}^2$, $\sigma_{b_\omega}^2$ | Continuous-time IMU noise densities: diagonal $\boldsymbol\Sigma_a$ ($\mathrm{m^2/s^3}$), isotropic gyro/biases ($\mathrm{rad^2/s}$, $\mathrm{m^2/s^5}$, $\mathrm{rad^2/s^3}$) |
| $\boldsymbol\Sigma_c^{\mathrm{st}}$, $\boldsymbol\Sigma_c^{\mathrm{sw}}$; $\sigma_c^2$ | Bloesch diagonal stance/swing slip densities; Hartley isotropic stance slip density ($\mathrm{m^2/s}$) |
| $\sigma_{\mathbf q}^2$, $\boldsymbol\Sigma_{\mathrm{kin}}$ | Per-sample joint encoder variance ($\mathrm{rad^2}$) and diagonal kinematic-model covariance in $\mathcal B$ ($\mathrm{m^2}$) |
| $\mathbf U$ | Four-dimensional unobservable subspace (3D world translation + 1D yaw about gravity) |

---

## 2. Lie Groups & Integrated Rotations

### 2.1 $SO(3)$ Exponential, Logarithm, and Jacobians

With $\theta = \lVert\boldsymbol\phi\rVert$, the $SO(3)$ exponential is Rodrigues' formula, and its right and left Jacobians govern first-order perturbations on the right or left:

$$
\begin{aligned}
\operatorname{Exp}(\boldsymbol\phi) &= \mathbb I + \frac{\sin\theta}{\theta}[\boldsymbol\phi]_\times + \frac{1 - \cos\theta}{\theta^2}[\boldsymbol\phi]_\times^2, &
\operatorname{Exp}(\boldsymbol\phi + \boldsymbol\epsilon) &\approx \operatorname{Exp}(\boldsymbol\phi)\operatorname{Exp}(\mathbf J_r(\boldsymbol\phi)\boldsymbol\epsilon) \approx \operatorname{Exp}(\mathbf J_l(\boldsymbol\phi)\boldsymbol\epsilon)\operatorname{Exp}(\boldsymbol\phi), \\
\mathbf J_r(\boldsymbol\phi) &= \mathbb I - \frac{1 - \cos\theta}{\theta^2}[\boldsymbol\phi]_\times + \frac{\theta - \sin\theta}{\theta^3}[\boldsymbol\phi]_\times^2, &
\mathbf J_r^{-1}(\boldsymbol\phi) &= \mathbb I + \tfrac12[\boldsymbol\phi]_\times + \Big(\frac{1}{\theta^2} - \frac{1 + \cos\theta}{2\theta\sin\theta}\Big)[\boldsymbol\phi]_\times^2,
\end{aligned}
$$

with $\mathbf J_l(\boldsymbol\phi) = \mathbf J_r(-\boldsymbol\phi) = \mathbf J_r(\boldsymbol\phi)^\top$ and $\mathbf J_l^{-1}(\boldsymbol\phi) = \mathbf J_r^{-1}(-\boldsymbol\phi)$. The logarithm extracts the rotation vector with $\theta \in [0, \pi)$ via $\operatorname{atan2}$ from both the skew part and the trace:

$$
\operatorname{Log}(\mathbf R) = \frac{\theta}{2\sin\theta}\big(\mathbf R - \mathbf R^\top\big)^\vee,
\qquad
\theta = \operatorname{atan2}\Big(\tfrac12\big\lVert(\mathbf R - \mathbf R^\top)^\vee\big\rVert,\ \tfrac12(\operatorname{tr}\mathbf R - 1)\Big).
$$

### 2.2 Integrated Rotation Matrices $\boldsymbol\Gamma_n$

The **integrated rotation matrices** are shifted-factorial series of the rotation matrix exponential:

$$
\boldsymbol\Gamma_n(\boldsymbol\omega, \delta t) = \sum_{j=0}^{\infty} \frac{\delta t^{\,j+n}}{(j+n)!}\,[\boldsymbol\omega]_\times^j ,
\qquad \boldsymbol\Gamma_0 = \operatorname{Exp}(\boldsymbol\omega\,\delta t), \quad \boldsymbol\Gamma_1 = \delta t\,\mathbf J_l(\boldsymbol\omega\,\delta t),
\qquad \boldsymbol\Gamma_{n+1}(\boldsymbol\omega, \delta t) = \int_0^{\delta t}\boldsymbol\Gamma_n(\boldsymbol\omega, s)\,\mathrm ds .
$$

Here $\boldsymbol\omega$ is always an angular **rate** and $\delta t$ a step length (never a rotation increment). With $\theta = \lVert\boldsymbol\omega\rVert\delta t$ and $\mathbf u = \boldsymbol\omega / \lVert\boldsymbol\omega\rVert$, their closed forms are:

$$
\begin{aligned}
\boldsymbol\Gamma_0 &= \mathbb I + \sin\theta\,[\mathbf u]_\times + (1 - \cos\theta)\,[\mathbf u]_\times^2, \\
\boldsymbol\Gamma_1 &= \delta t\Big(\mathbb I + \frac{1 - \cos\theta}{\theta}[\mathbf u]_\times + \frac{\theta - \sin\theta}{\theta}[\mathbf u]_\times^2\Big), \\
\boldsymbol\Gamma_2 &= \delta t^2\Big(\tfrac12\mathbb I + \frac{\theta - \sin\theta}{\theta^2}[\mathbf u]_\times + \frac{\tfrac12\theta^2 + \cos\theta - 1}{\theta^2}[\mathbf u]_\times^2\Big), \\
\boldsymbol\Gamma_3 &= \delta t^3\Big(\tfrac16\mathbb I + \frac{\tfrac12\theta^2 + \cos\theta - 1}{\theta^3}[\mathbf u]_\times + \frac{\tfrac16\theta^3 - \theta + \sin\theta}{\theta^3}[\mathbf u]_\times^2\Big).
\end{aligned}
$$

### 2.3 Extended Special Euclidean Group $SE_{2+m}(3)$

Hartley's invariant filter and invariant MHE embed the base rotation, base velocity, base position, and $m$ active foot positions into one element of the matrix Lie group $SE_{2+m}(3)$ (a square matrix of size $5 + m$):

$$
\mathbf X =
\begin{bmatrix}
\mathbf R & \mathbf t_1 & \cdots & \mathbf t_{2+m} \\
\mathbf 0 & & \mathbb I_{2+m} &
\end{bmatrix} \equiv \big(\mathbf R,\ \mathbf t_1, \dots, \mathbf t_{2+m}\big).
$$

Its inverse is $\mathbf X^{-1} = (\mathbf R^\top,\ -\mathbf R^\top\mathbf t_1, \dots, -\mathbf R^\top\mathbf t_{2+m})$, and group multiplication acts columnwise: $\mathbf X_1\mathbf X_2 = (\mathbf R_1\mathbf R_2,\ \mathbf R_1\mathbf t'_1 + \mathbf t_1, \dots)$. A tangent vector $\boldsymbol\xi = (\boldsymbol\phi, \boldsymbol\rho_1, \dots, \boldsymbol\rho_{2+m}) \in \mathbb R^{9+3m}$ maps to the Lie algebra via the hat map, yielding closed-form $\operatorname{Exp}$ and $\operatorname{Log}$:

$$
\boldsymbol\xi^\wedge =
\begin{bmatrix}
[\boldsymbol\phi]_\times & \boldsymbol\rho_1 & \cdots & \boldsymbol\rho_{2+m} \\
\mathbf 0 & & \mathbf 0 &
\end{bmatrix},
\qquad
\operatorname{Exp}(\boldsymbol\xi) = \big(\operatorname{Exp}(\boldsymbol\phi),\ \mathbf J_l(\boldsymbol\phi)\boldsymbol\rho_1,\ \dots,\ \mathbf J_l(\boldsymbol\phi)\boldsymbol\rho_{2+m}\big),
$$

with $\operatorname{Log}(\mathbf X) = (\boldsymbol\phi,\ \mathbf J_l^{-1}(\boldsymbol\phi)\mathbf t_1, \dots)$ for $\boldsymbol\phi = \operatorname{Log}(\mathbf R)$.

The **adjoint** $\operatorname{Ad}_{\mathbf X}$ moves tangent vectors across group elements via $\mathbf X\operatorname{Exp}(\boldsymbol\xi) = \operatorname{Exp}(\operatorname{Ad}_{\mathbf X}\boldsymbol\xi)\,\mathbf X$, and $\operatorname{ad}_{\boldsymbol\xi}\boldsymbol\eta = [\boldsymbol\xi, \boldsymbol\eta]$ is the Lie bracket:

$$
\operatorname{Ad}_{\mathbf X} =
\begin{bmatrix}
\mathbf R & & & \\
[\mathbf t_1]_\times\mathbf R & \mathbf R & & \\
\vdots & & \ddots & \\
[\mathbf t_{2+m}]_\times\mathbf R & & & \mathbf R
\end{bmatrix},
\qquad
\operatorname{ad}_{\boldsymbol\xi} =
\begin{bmatrix}
[\boldsymbol\phi]_\times & & & \\
[\boldsymbol\rho_1]_\times & [\boldsymbol\phi]_\times & & \\
\vdots & & \ddots & \\
[\boldsymbol\rho_{2+m}]_\times & & & [\boldsymbol\phi]_\times
\end{bmatrix},
\qquad
\operatorname{Ad}_{\mathbf X}^{-1} = \operatorname{Ad}_{\mathbf X^{-1}}.
$$

For MHE Jacobians away from zero residual, the group's left and right Jacobians satisfy

$$
\operatorname{Log}\big(\operatorname{Exp}(\boldsymbol\epsilon)\operatorname{Exp}(\mathbf r)\big) \approx \mathbf r + \mathbf J_l^{-1}(\mathbf r)\,\boldsymbol\epsilon,
\qquad
\operatorname{Log}\big(\operatorname{Exp}(\mathbf r)\operatorname{Exp}(\boldsymbol\epsilon)\big) \approx \mathbf r + \mathbf J_r^{-1}(\mathbf r)\,\boldsymbol\epsilon,
$$

with $\mathbf J_r(\boldsymbol\xi) = \mathbf J_l(-\boldsymbol\xi)$ and $\mathbf J_l(\boldsymbol\xi) = \operatorname{Ad}_{\operatorname{Exp}(\boldsymbol\xi)}\mathbf J_r(\boldsymbol\xi)$. $\mathbf J_l(\boldsymbol\xi)$ is block lower triangular with $\mathbf J_l(\boldsymbol\phi)$ on the diagonal and the $SE(3)$ coupling block $\mathbf C(\boldsymbol\phi, \boldsymbol\rho_j)$ below it:

$$
\begin{aligned}
\mathbf C(\boldsymbol\phi, \boldsymbol\rho) = {} & \tfrac12\boldsymbol\rho_\times + c_1\big(\boldsymbol\phi_\times\boldsymbol\rho_\times + \boldsymbol\rho_\times\boldsymbol\phi_\times + \boldsymbol\phi_\times\boldsymbol\rho_\times\boldsymbol\phi_\times\big) \\
& + c_2\big(\boldsymbol\phi_\times^2\boldsymbol\rho_\times + \boldsymbol\rho_\times\boldsymbol\phi_\times^2 - 3\boldsymbol\phi_\times\boldsymbol\rho_\times\boldsymbol\phi_\times\big) + c_3\big(\boldsymbol\phi_\times\boldsymbol\rho_\times\boldsymbol\phi_\times^2 + \boldsymbol\phi_\times^2\boldsymbol\rho_\times\boldsymbol\phi_\times\big), \\
c_1 = {} & \frac{\theta - \sin\theta}{\theta^3}, \qquad c_2 = \frac{\theta^2 + 2\cos\theta - 2}{2\theta^4}, \qquad c_3 = \frac{2\theta - 3\sin\theta + \theta\cos\theta}{2\theta^5},
\end{aligned}
$$

where $\boldsymbol\phi_\times = [\boldsymbol\phi]_\times$, $\boldsymbol\rho_\times = [\boldsymbol\rho]_\times$. Its inverse $\mathbf J_l^{-1}(\boldsymbol\xi)$ has $\mathbf J_l^{-1}(\boldsymbol\phi)$ on the diagonal and $-\mathbf J_l^{-1}(\boldsymbol\phi)\,\mathbf C(\boldsymbol\phi, \boldsymbol\rho_j)\,\mathbf J_l^{-1}(\boldsymbol\phi)$ in the lower blocks.

---

## 3. Sensor Models

### 3.1 Inertial Measurement Unit (IMU)

The accelerometer measures **specific force** (linear acceleration minus gravity in $\mathcal B$) and the gyroscope measures body angular rate, each corrupted by a slowly drifting random-walk bias and continuous-time white Gaussian noise:

$$
{}^{\mathcal B}\tilde{\mathbf a} = ({}^{\mathcal W}\mathbf R_{\mathcal B})^\top(\dot{\mathbf v}_b - \mathbf g) + \mathbf b_a + \mathbf n_a, \qquad
{}^{\mathcal B}\tilde{\boldsymbol\omega} = {}^{\mathcal B}\boldsymbol\omega + \mathbf b_\omega + \mathbf n_\omega, \qquad
\dot{\mathbf b}_a = \mathbf n_{b_a}, \quad \dot{\mathbf b}_\omega = \mathbf n_{b_\omega},
$$

with continuous-time spectral densities $\boldsymbol\Sigma_a$ (diagonal in $\mathcal B$), $\sigma_\omega^2\mathbb I_3$, $\sigma_{b_a}^2\mathbb I_3$, and $\sigma_{b_\omega}^2\mathbb I_3$. At rest, the accelerometer reads $-({}^{\mathcal W}\mathbf R_{\mathcal B})^\top\mathbf g$, pointing upward. Every density is strictly positive and finite, so biases are always estimated.

:::{important}
**Practical departures from textbook IMU assumptions:**

1. **Diagonal accelerometer density $\boldsymbol\Sigma_a$**: Calibration consistently finds body axes separated by 1–3 orders of magnitude on hardware (e.g., vertical impact axis vs. lateral axes). Both models use a diagonal $\boldsymbol\Sigma_a$ in $\mathcal B$ while keeping gyro and bias densities isotropic.
2. **IMU lag and zero-order hold (`imu.hold`)**: Each interval $[t_k, t_{k+1})$ holds one uninterpolated raw IMU sample constant so noise stays white. When the IMU lags the joint clock (`hold: nearest_to_midpoint`, e.g., B1's $2.35\ \mathrm{ms}$ lag at $\delta t = 5\ \mathrm{ms}$), interval $k$ holds raw sample $k + j$ with $j = \operatorname{round}(\mathrm{lag}/\delta t + \tfrac12) \in \{0, 1\}$. For a synchronized IMU read in the same cycle (`hold: interval_start`, e.g., G1), interval $k$ holds sample $k$.
3. **Specific-force scale $s_a$**: Every raw accelerometer reading is multiplied by $s_a = \lVert\mathbf g\rVert / \lVert\bar{\mathbf a}\rVert$ measured over the startup still window (correcting hardware gain errors, such as B1 reading ~1.5 % below $\lVert\mathbf g\rVert$ at rest).
4. **Repeated IMU samples**: Identical consecutive 6-axis IMU packets (e.g., 422 packets on B1) are held as read — never interpolated forward, which is non-causal.
:::

### 3.2 Leg Kinematics & Coupled Measurement Noise

Forward kinematics maps joint angles $\tilde{\mathbf q}_k$ to each contact point relative to the IMU in body coordinates, $\mathbf y_{i,k} = \mathrm{fk}_i(\tilde{\mathbf q}_k) \in \mathbb R^3$:

$$
\mathbf y_{i,k} = {}^{\mathcal B}\mathbf r_{b,c_i} + \mathbf n_{y_i} = ({}^{\mathcal W}\mathbf R_{\mathcal B_k})^\top\big(\mathbf p_{c_i,k} - \mathbf p_{b,k}\big) + \mathbf n_{y_i}.
$$

Two independent per-sample error sources enter the measurement noise: joint encoder noise mapped through the full-robot kinematic Jacobian $\mathbf J_{i,k} = \partial\mathrm{fk}_i/\partial\mathbf q$ at $\tilde{\mathbf q}_k$, plus kinematic-model error $\boldsymbol\Sigma_{\mathrm{kin}}$ (link lengths, foot radius, compliance), diagonal in $\mathcal B$. Stacking the contacts used at step $k$:

$$
\mathbf R_{\mathbf y,k} = \sigma_{\mathbf q}^2\,\mathbf J_k\mathbf J_k^\top + \operatorname{blockDiag}(\boldsymbol\Sigma_{\mathrm{kin}}, \dots, \boldsymbol\Sigma_{\mathrm{kin}}),
\qquad
\mathbf J_k = \begin{bmatrix} \mathbf J_{i_1,k} \\ \mathbf J_{i_2,k} \\ \vdots \end{bmatrix}.
$$

- When two contact chains share a joint (e.g., a waist joint under a torso-mounted IMU), the off-diagonal blocks $\sigma_{\mathbf q}^2\mathbf J_{i,k}\mathbf J_{j,k}^\top$ capture the exact cross-contact correlation.
- On a quadruped with trunk IMU or humanoid with pelvis IMU, chains are disjoint and $\mathbf R_{\mathbf y,k}$ reduces to block-diagonal $\mathbf R_{i,k} = \sigma_{\mathbf q}^2\mathbf J_{i,k}\mathbf J_{i,k}^\top + \boldsymbol\Sigma_{\mathrm{kin}}$.
- Unlike the original Hartley papers (which omit $\boldsymbol\Sigma_{\mathrm{kin}}$), both families share this unified noise model. $\mathbf R_{\mathbf y,k}$ depends only on measured angles (never on the state) and is a per-sample covariance (not scaled by $\delta t$).

**Repeated (stale) joint packets.** When every joint angle repeats the previous sample identically ($\mathrm{stale}_k$, e.g., 425 samples on B1), using it for a planted foot would double-count the same measurement:

- **Bloesch** uses $\mathbf y_{i,k}$ when $\mathrm{use}_{i,k} = \neg(\mathrm{stale}_k \wedge i \in \mathcal C_k)$ (drops stance feet, keeps swing feet whose footholds are free states).
- **Hartley** skips all kinematic corrections at a stale sample and defers any touchdown flagged there to the next fresh sample.

---

## 4. Continuous-Time Process Model & Contact Rules

Inverting the IMU equations yields the continuous-time stochastic differential equations shared by all estimators:

$$
\begin{aligned}
\dot{\mathbf p}_b &= \mathbf v_b, &
\dot{\mathbf v}_b &= {}^{\mathcal W}\mathbf R_{\mathcal B}\big({}^{\mathcal B}\tilde{\mathbf a} - \mathbf b_a - \mathbf n_a\big) + \mathbf g, &
{}^{\mathcal W}\dot{\mathbf R}_{\mathcal B} &= {}^{\mathcal W}\mathbf R_{\mathcal B}\,\big[{}^{\mathcal B}\tilde{\boldsymbol\omega} - \mathbf b_\omega - \mathbf n_\omega\big]_\times, \\
\dot{\mathbf p}_{c_i} &= {}^{\mathcal W}\mathbf R_{\mathcal B}\,\mathbf n_{c_i}, &
\dot{\mathbf b}_a &= \mathbf n_{b_a}, &
\dot{\mathbf b}_\omega &= \mathbf n_{b_\omega} ,
\end{aligned}
$$

where $\mathbf n_{c_i}$ is white foot-slip velocity with density $\boldsymbol\Sigma_{c_i}$ expressed in $\mathcal B$. Neither model introduces a ground plane, zero-velocity hard constraint, or contact-force state; the torque-only GMO front end ({doc}`contact_gmo`) enters exclusively through per-sample flags $\mathcal C_k$ and contact probabilities $p_{i,k}$:

- **Interval AND rule**: A contact is treated as planted over $[t_k, t_{k+1}]$ only if flagged at **both** endpoints, $i \in \mathcal C_k \cap \mathcal C_{k+1}$. Using only one endpoint would anchor a lifting or landing foot for one sample and inject foot velocity into the base at every stride.
- **Probabilistic slip scaling**: Each stance interval scales its base slip density by

  $$
  s_{i,k} = \frac{1}{\min(p_{i,k}, p_{i,k+1}) + \epsilon}, \qquad \epsilon = 10^{-3} .
  $$

  Setting $s_{i,k} \equiv 1$ recovers the unweighted textbook models.

---

## 5. Still-Window Initialization

Every online run and recorded log begins at the end of a **still window** (`startup.still_s`, default `2.0 s`, or the log's own still segment if shorter), during which the robot stands motionless with all feet loaded. Samples inside the still window are used strictly for initialization and never replayed into the filter or MHE:

1. **Accelerometer scale**: $s_a = \lVert\mathbf g\rVert / \lVert\bar{\mathbf a}\rVert$ from the mean raw specific force $\bar{\mathbf a}$.
2. **Initial roll & pitch**: Align body up with $\bar{\mathbf a}/\lVert\bar{\mathbf a}\rVert$ so $({}^{\mathcal W}\hat{\mathbf R}_{\mathcal B_0})^\top\mathbf e_z = \bar{\mathbf a}/\lVert\bar{\mathbf a}\rVert$; yaw starts at $\psi_0 = 0$ and position at $\hat{\mathbf p}_{b,0} = \mathbf 0$ (arbitrary gauge).
3. **Initial velocity & biases**: $\hat{\mathbf v}_{b,0} = \mathbf 0$, $\hat{\mathbf b}_{a,0} = \mathbf 0$, and $\hat{\mathbf b}_{\omega,0} = \bar{\boldsymbol\omega}$ (mean raw gyro rate).
4. **GMO standing load $L$**: The contact front end runs from the start of the still window (initialized in swing) and measures the median per-contact normal load $L$ to set its load-share thresholds ({doc}`contact_gmo`).
5. **Startup refusal (online safety gate)**: Start is refused — and buffering restarts from subsequent packets — if:
   - gyro RMS about its mean exceeds `0.05 rad/s`,
   - specific-force RMS about its mean exceeds `0.5 m/s²`,
   - mean specific-force norm is below $\tfrac12\lVert\mathbf g\rVert$, or
   - any contact is out of stance at the end of the still window.
6. **Diagonal base prior $\mathbf P_{\mathrm{base}}$**: Shared by B1 and G1 in Bloesch error coordinates $(\delta\mathbf p_b, \delta\mathbf v_b, \delta\boldsymbol\theta, \delta\mathbf b_a, \delta\mathbf b_\omega)$ with standard deviations `(1 mm, 0.02 m/s, 5 mrad, 0.05 m/s², 3e-4 rad/s)`. The prior is an initial condition and is never calibrated.

---

## 6. Floating-Point Numerical Precision

Small angles are the normal operating regime at 200–500 Hz (at 200 Hz and $1\ \mathrm{rad/s}$, $\theta = 5\times 10^{-3}\ \mathrm{rad}$), where analytical Lie-group formulas suffer catastrophic cancellation ($0/0$). All Python, JAX, and C++17 implementations enforce the following precision switches:

| Primitive | Switch Threshold | Small-Angle Branch |
| :--- | :--- | :--- |
| $SO(3)$ $\operatorname{Exp}$, $\operatorname{Log}$, $\mathbf J_r$, $\mathbf J_r^{-1}$ | $\theta < 10^{-4}\ \mathrm{rad}$ | 2-term Taylor polynomials (exact to float64 rounding); half-angle $\tfrac12(\sin(\theta/2)/(\theta/2))^2$ for $(1-\cos\theta)/\theta^2$ above switch; $\operatorname{Log}$ uses $\operatorname{atan2}$ and refuses within $10^{-6}$ of $\pi$ |
| Integrated rotations $\boldsymbol\Gamma_0, \dots, \boldsymbol\Gamma_3$ | $\theta = \lVert\boldsymbol\omega\rVert\delta t < 0.1\ \mathrm{rad}$ | 10-term power series (closed forms lose $\sim 10^{-10}$ at $\theta = 10^{-2}$) |
| $SE_{2+m}(3)$ Jacobian coeffs $c_1, c_2, c_3$ | $\theta < 2.0\ \mathrm{rad}$ | 18-term alternating series ($c_2$ cancels as $\epsilon_{\mathrm{mach}}/\theta^4$ in closed form) |
| Hartley $\boldsymbol\Psi_1, \boldsymbol\Psi_2$ double series | $\theta < 0.1$ / $\theta < 1.0$ | Summed to $i + j \le 8$ below $0.1$, $i + j \le 18$ below $1.0$; Van Loan matrix exponential above $1.0$ |
| Van Loan $30\times 30$ exponential | Always | Computed in diagonal coordinates $\boldsymbol\Lambda$ scaled by each block's leading standard deviation ($\sigma_\omega\sqrt{\delta t}$, $\sigma_a\sqrt{\delta t}$, $\sigma_a\sqrt{\delta t^3/3}$, $\sigma_{b_\omega}\sqrt{\delta t}$, $\sigma_{b_a}\sqrt{\delta t}$) because blocks span $> 15$ orders of magnitude |

::::{dropdown} Explicit Taylor series for $SO(3)$ and $SE_{2+m}(3)$ primitives
For $\theta < 10^{-4}$:

$$
\frac{\sin\theta}{\theta} \approx 1 - \frac{\theta^2}{6}, \quad
\frac{1 - \cos\theta}{\theta^2} \approx \frac12 - \frac{\theta^2}{24}, \quad
\frac{\theta - \sin\theta}{\theta^3} \approx \frac16 - \frac{\theta^2}{120}, \quad
\frac{1}{\theta^2} - \frac{1 + \cos\theta}{2\theta\sin\theta} \approx \frac1{12} + \frac{\theta^2}{720}, \quad
\frac{\theta}{\sin\theta} \approx 1 + \frac{\theta^2}{6}.
$$

For $SE_{2+m}(3)$ left Jacobian coefficients below $\theta = 2\ \mathrm{rad}$:

$$
c_1 = \sum_{j \ge 0}\frac{(-1)^j\theta^{2j}}{(2j+3)!}, \qquad
c_2 = \sum_{j \ge 0}\frac{(-1)^j\theta^{2j}}{(2j+4)!}, \qquad
c_3 = \sum_{j \ge 0}\frac{(-1)^j(j+1)\,\theta^{2j}}{(2j+5)!}.
$$

For Van Loan scaling, with $\boldsymbol\Lambda$ the diagonal matrix of block-wise leading standard deviations ($\sigma_a^2 = \max(\boldsymbol\Sigma_a)$):

$$
\mathbf A_s = \boldsymbol\Lambda^{-1}\mathbf A^{\mathrm L}\boldsymbol\Lambda, \qquad
\mathbf Q_s = \boldsymbol\Lambda^{-1}\mathbf Q_c\boldsymbol\Lambda^{-1}, \qquad
\boldsymbol\Phi^{\mathrm L}_k = \boldsymbol\Lambda\boldsymbol\Phi_s\boldsymbol\Lambda^{-1}, \qquad
\mathbf Q^{\mathrm L}_k = \boldsymbol\Lambda\mathbf Q^{\mathrm L}_s\boldsymbol\Lambda.
$$
::::
