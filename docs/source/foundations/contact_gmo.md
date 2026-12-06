# Contact Front End (Generalized Momentum Observer)

Every estimator in `legged_estimation` — EKF and MHE alike, in Python (`src/legged_estimation/data/frontend.py`) and in C++17 (`deploy/online_core/src/torque_frontend.cpp`) — consumes contact events from **one shared, causal, torque-only front end** built on a **Generalized Momentum Observer (GMO)** {cite}`deluca2005sensorless,bledt2018contact`.

:::{important}
**Strictly Estimation-Independent & Foot-Sensor-Free.**
The GMO reads only joint angles $\mathbf q$, joint velocities $\dot{\mathbf q}$, joint torques $\boldsymbol\tau$, and raw IMU angular rate & specific force. **No state estimate, motion-capture truth, or hardware foot-force sensor ever enters the front end.** Its outputs $(n_{i,k}, C_{i,k}, p_{i,k}, s_{i,k})$ are treated as pure sensor data shared identically across every estimator.
:::

![Torque-Only GMO Contact Front End vs Motion Capture on Unitree B1](/figures/readme/b1_contact_frontend.png)

*Causal torque-only GMO normal forces, hysteresis contact flags, and contact probabilities on Unitree B1 compared against motion-capture ground truth.*

---

## 1. Estimation-Independent Generalized Momentum Observer (GMO)

The robot dynamics are built in Pinocchio from the URDF augmented with each joint's reflected rotor inertia (**armature**), which standard URDFs omit.

To break the circular dependency between contact detection and floating-base state estimation, the GMO evaluates only the **joint-space rows** (subscript $J$) of the floating-base equations of motion in the body frame, with base linear velocity set to zero, base angular velocity taken directly from the gyroscope, and gravity replaced by minus the scaled IMU specific force $-\mathbf f_s$:

$$
\dot{\boldsymbol\pi} + \mathbf b - \boldsymbol\tau = \mathbf J^\top\mathbf f,
\qquad
\boldsymbol\pi = \big[\mathbf M(\mathbf q)\boldsymbol\nu\big]_J,
\qquad
\mathbf b = \mathbf M_{J,v}\,\mathbf f_s - \big[\mathbf C(\mathbf q, \boldsymbol\nu)^\top\boldsymbol\nu\big]_J ,
$$

where $\dot{\mathbf M} = \mathbf C + \mathbf C^\top$ is the skew-symmetric Coriolis factorization, $\mathbf M_{J,v}$ couples base linear acceleration into the joints, and $\mathbf J^\top \mathbf f$ maps contact forces into external joint torques $\boldsymbol\tau_{\mathrm{ext}}$. Crucially, **no joint acceleration $\ddot{\mathbf q}$ is ever differentiated**.

### Discrete Backward-Euler Residual Observer

Introducing the first-order low-pass filtered external torque observer with gain $K > 0$ ($K = 75\ \mathrm{s}^{-1}$ on both B1 and G1):

$$
\dot{\mathbf y} = K\big(\mathbf z - \mathbf y\big),
\qquad
\mathbf z = K\boldsymbol\pi + \boldsymbol\tau - \mathbf b,
\qquad
\hat{\boldsymbol\tau}_{\mathrm{ext}} = K\boldsymbol\pi - \mathbf y .
$$

Discretizing with backward Euler over the interval $h_k = (k - j)\,\delta t$ since the last fresh joint packet $j$:

$$
\bar{\mathbf y}_k = \gamma_k\,\bar{\mathbf y}_j + (1 - \gamma_k)\,\mathbf z_k,
\qquad
\gamma_k = \frac{1}{1 + K h_k},
\qquad
\hat{\boldsymbol\tau}_{\mathrm{ext},k} = K\boldsymbol\pi_k - \bar{\mathbf y}_k ,
$$

initialized at $\bar{\mathbf y}_0 = \mathbf z_0$ (so $\hat{\boldsymbol\tau}_{\mathrm{ext},0} = \mathbf b_0 - \boldsymbol\tau_0$).

- **Stale packet handling**: When a sample repeats the previous joint angles identically ($\mathrm{stale}_k$), all GMO outputs and hysteresis counters are held constant; the next fresh packet advances the observer and the specific-force filter across the full elapsed interval $h_k$.

### Contact Force Recovery & Normal Projection

Each contact force in $\mathcal B$ is recovered from $\mathbf J^\top \mathbf f = \hat{\boldsymbol\tau}_{\mathrm{ext}}$ via damped least squares:

$$
\mathbf f_k = \big(\mathbf J_k\mathbf J_k^\top + \lambda\,\mathbb I\big)^{-1}\mathbf J_k\,\hat{\boldsymbol\tau}_{\mathrm{ext},k},
\qquad
\lambda = 10^{-8}\max\operatorname{diag}(\mathbf J_k\mathbf J_k^\top).
$$

- On a quadruped (Unitree B1), $\mathbf J_k\mathbf J_k^\top$ decouples into one $3\times 3$ block per leg.
- On a humanoid (Unitree G1), each 6-DoF leg yields a 3D point force at the designated contact frame (exact when joint torques balance a pure force without ankle moment).

The **normal contact force** $n_{i,k}$ is the projection of $\mathbf f_{i,k}$ along the unit direction $\mathbf u_k$ of the IMU specific force low-passed at the same gain $K$:

$$
\mathbf s_k = \gamma_k\,\mathbf s_j + (1 - \gamma_k)\,\mathbf f_{s,k},
\qquad
\mathbf u_k = \frac{\mathbf s_k}{\lVert\mathbf s_k\rVert},
\qquad
n_{i,k} = \mathbf f_{i,k} \cdot \mathbf u_k .
$$

If $\lVert\mathbf s_k\rVert < 10^{-6}\ \mathrm{m/s^2}$ (e.g., free fall), the previous unit normal $\mathbf u$ is held.

---

## 2. Load-Normalized Hysteresis Flags & Contact Probabilities

From each contact's normal force $n_{i,k}$, the front end outputs both a binary **contact flag** $C_{i,k}$ and a smooth **contact probability** $p_{i,k}$:

1. **Asymmetric hysteresis (`C_{i,k}`)**:
   - **Enter stance**: requires $n_{i,k} \ge F_{\mathrm{enter}}$ for **two consecutive fresh samples** (`enter_after_s = dt`).
   - **Leave stance**: transitions to swing on the **first sample** with $n_{i,k} < F_{\mathrm{leave}}$ ($F_{\mathrm{leave}} < F_{\mathrm{enter}}$).
   - *Design rationale*: Starting stance slightly late only forfeits one sample of kinematic information, whereas leaving stance late anchors a lifting foot and drags the base estimate at every stride.

2. **Logistic contact probability (`p_{i,k}`)**:

   $$
   p_{i,k} = \frac{1}{1 + \exp\big(-(n_{i,k} - F_0)/s\big)} .
   $$

### Cross-Robot Generalization via Load Shares

Rather than hardcoding forces in newtons, all four force thresholds are defined as **dimensionless shares of the standing load $L$** measured automatically over the startup still window (before any contact flag is read):

$$
(F_{\mathrm{enter}},\ F_{\mathrm{leave}},\ F_0,\ s) = (0.596,\ 0.298,\ 0.893,\ 0.0893)\,L,
\qquad
L = \operatorname*{median}_{k \in \text{still}}\ \frac{1}{n_c}\sum_{i=1}^{n_c} n_{i,k} .
$$

The ratios originate from Unitree B1's thresholds `(100, 50, 150, 15) N` divided by its standing per-foot load of `167.9 N`, and transfer **without modification** to every robot in the repository:

:::{tip}
**Why load shares matter on Unitree G1.**
When placing G1's contact point at the **toe** (0.08 m ahead of the sole frame `LL_FOOT`), the static torque balance during flat-footed standing estimates only `~89–100 N` per foot (vs. `176 N` at the sole frame for the 35.8 kg robot). Fixed 100 N thresholds refuse startup on **22 of 48 G1 logs**; load-normalized shares adapt automatically to the contact point's lever arm and succeed on **48 of 48 logs** (see {doc}`../results/g1`).
:::

---

## 3. Probabilistic Slip Density Scaling

Each estimator's interval stance slip density is scaled by the GMO's contact probabilities at both endpoints of $[t_k, t_{k+1}]$:

$$
s_{i,k} = \frac{1}{\min(p_{i,k}, p_{i,k+1}) + \epsilon}, \qquad \epsilon = 10^{-3} .
$$

This formula is the exact **expected precision** (up to relative $O(\epsilon)$ with $\epsilon = \sigma_{\mathrm{st}}^2/\sigma_{\mathrm{sw}}^2$) of a binary mixture whose slip variance is $\sigma_{\mathrm{st}}^2$ with probability $p$ and $\sigma_{\mathrm{sw}}^2$ with probability $1 - p$:

$$
\frac{p}{\sigma_{\mathrm{st}}^2} + \frac{1 - p}{\sigma_{\mathrm{sw}}^2} = \frac{p + (1 - p)\epsilon}{\sigma_{\mathrm{st}}^2} \approx \frac{p + \epsilon}{\sigma_{\mathrm{st}}^2} .
$$

Taking $\min(p_{i,k}, p_{i,k+1})$ is the continuous counterpart of the binary **AND rule** ($i \in \mathcal C_k \cap \mathcal C_{k+1}$). The two model families consume $(C_{i,k}, s_{i,k})$ differently:

| Family | Stance Interval ($i \in \mathcal C_k \cap \mathcal C_{k+1}$) | Swing / Transition Interval |
| :--- | :--- | :--- |
| **Bloesch** (EKF & MHE) | $s_{i,k}\,\boldsymbol\Sigma_c^{\mathrm{st}}$ (diagonal in $\mathcal B$) | $\boldsymbol\Sigma_c^{\mathrm{sw}}$ (large finite diagonal, ignoring $s_{i,k}$ so a swinging foot never drags the base) |
| **Hartley** (InEKF & InMHE) | $s_{i,k}\,\sigma_c^2\,\mathbb I_3$ (isotropic, preserving exact decoupled foot blocks in $\mathbf Q^{\mathrm L}_k$) | Foot is removed from the $SE_{2+m}(3)$ state |

With $s_{i,k} \equiv 1$, both families reduce to their published formulations.

---

## 4. Self-Supervised Rotor Armature Identification

Standard URDFs omit actuator rotor inertia reflected through the gearbox (**armature** $a$), which adds $a\,\dot{\mathbf q}$ to the joint momentum $\boldsymbol\pi$ and causes large false torque spikes during fast leg swings.

Because $\boldsymbol\pi$ is linear in $a$, the GMO external torque on any joint with armature $a$ is strictly affine:

$$
\hat{\boldsymbol\tau}_{\mathrm{ext}}(a) = \mathbf r_0 + a\,\mathbf u ,
$$

where $\mathbf r_0$ is the GMO residual with zero armature and $\mathbf u$ is the same causal observer applied to $\dot{\mathbf q}$ alone ($\mathbf b = \mathbf 0$, $\boldsymbol\tau = \mathbf 0$). On interior swing samples — stripped of `ceil(4 / (K dt))` margin samples (~4 filter time constants) around every contact transition so low-pass tails do not bias the fit — the true external contact force is zero. Grouping joints by kinematic chain depth $g$ (e.g., hip, thigh, calf) yields a closed-form least-squares fit:

$$
a_g = \max\!\left(0,\ -\frac{\sum_{(k,j) \in \mathcal S_g} r_{0,k,j}\,u_{k,j}}{\sum_{(k,j) \in \mathcal S_g} u_{k,j}^2}\right).
$$

**Motion-capture-free fixed-point iteration (`fit_armature`):**
1. Initialize $a^{(0)} = 0$ and run the GMO to obtain initial swing labels.
2. Fit $a^{(t+1)}$ over interior swing samples and re-label the log with the updated GMO.
3. Repeat until two consecutive iterations select the exact same swing mask.

On Unitree B1 (via `python scripts/frontend.py armature`), this self-supervised fixed point converges to `thigh = 0.08738 kg·m²`, `calf = 0.15339 kg·m²`, and `hip = 0.0 kg·m²`. On Unitree G1, the hardware's known reflected rotor inertias are supplied directly in `robots/g1_29dof/robot.yaml`.
