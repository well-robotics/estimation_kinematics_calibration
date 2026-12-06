# Window Solvers & Zero-Allocation C++17 Kernel

Four solver backends solve the exact same MHE windows (`src/legged_estimation/problems/`):

| Solver Backend | Implementation | Hartley InMHE Strategy | Bloesch MHE Strategy | Real-Time On-Robot? |
| :--- | :--- | :--- | :--- | :---: |
| **Custom C++17 Kernel** *(production)* | `cpp/` (Eigen-only, 0 heap allocs) | Chain-QR GN in body increments (`converged` or `p3`) | Chain-QR GN with Armijo retreat (`bloesch` or `p3`) | **Yes (`< 0.6 ms`)** |
| **Reference Gauss–Newton** *(gold oracle)* | `inference/reference_gn.py` (NumPy + CasADi AD) | Chain-QR GN in left increments (`converged`) | Chain-QR GN with Armijo retreat (`bloesch`) | No (14–15 ms) |
| **Fatrop** (via CasADi) | `inference/fatrop/ocp.py` | Outer GN loop: 1 QP per step from zero | Single exact-Hessian interior-point NLP with filter line search | No (11–52 ms) |
| **acados** (HPIPM SQP) | `inference/acados/stages.py` | Outer GN loop: 1 SQP iter per step from zero | Full-step GN SQP (up to 20 iters, no line search) | No (2.8–16 ms) |

Every solver is verified window-by-window across the full Unitree B1 log and G1 benchmarks to agree within **$10^{-3}\sigma$** of the reference Gauss–Newton in the window metric (`inference/window_metric.py`), and over B1's 42,600 steps the C++17 kernel matches Python to $\mathbf d^\top\mathbf P^{-1}\mathbf d \le 10^{-8}$.

:::{note}
A single OS process can load at most one external OCP backend because acados ships its own `libblasfeo.so.0` and CasADi's Fatrop plugin links conda's `libblasfeo`. `scripts/check.py` and `scripts/run.py` automatically isolate backends in separate processes.
:::

---

## 1. Chain-QR Gauss–Newton Sweep (SRIF + Square-Root RTS)

Both the reference Gauss–Newton and the custom C++17 kernel solve the linearized system $\min \tfrac12\lVert\mathbf e + \mathbf A\,\delta\mathbf x_{s:k}\rVert^2$ in **$O(N)$ time** without ever forming the ill-conditioned normal matrix $\boldsymbol\Lambda = \mathbf A^\top\mathbf A$.

### Forward QR Sweep

At node $j = s, \dots, k$, gather the carried triangular rows $(\bar{\mathsf R}_j, \bar{\mathbf d}_j)$ from node $j - 1$ together with the arrival (at $j = s$), kinematics of node $j$, and transition $(j, j+1)$. One Householder QR factorization reduces them in place:

$$
\begin{bmatrix} \mathbf A_{jj} & \mathbf A_{j,j+1} & \mathbf e_j \end{bmatrix} = \mathbf O_j
\begin{bmatrix}
\mathsf R_{jj} & \mathsf R_{j,j+1} & \mathbf d_j \\
\mathbf 0 & \bar{\mathsf R}_{j+1} & \bar{\mathbf d}_{j+1} \\
\mathbf 0 & \mathbf 0 & \ast
\end{bmatrix}.
$$

Every node checks its diagonal pivots: if $\min_l |(\mathsf R_{jj})_{ll}| \le 10^{-10}\max_l |(\mathsf R_{jj})_{ll}|$, the sweep fails (`UndeterminedNode`).

### Back Substitution, Step Norm & Free Newest Covariance

Solving the block upper-bidiagonal system $\mathsf R\,\delta\mathbf x = -\mathbf d$ backward from $k$ to $s$:

$$
\delta\mathbf x_k = -\mathsf R_{kk}^{-1}\mathbf d_k, \qquad
\delta\mathbf x_j = -\mathsf R_{jj}^{-1}\big(\mathbf d_j + \mathsf R_{j,j+1}\,\delta\mathbf x_{j+1}\big), \quad j = k - 1, \dots, s .
$$

Because orthogonal transformations preserve Euclidean norms:
- **Exact step norm & predicted decrease**: $n = \lVert\mathbf A\,\delta\mathbf x_{s:k}\rVert = \big(\sum_{j=s}^k \lVert\mathbf d_j\rVert^2\big)^{1/2}$ and $\Delta J_{\mathrm{pred}} = \tfrac12 n^2$.
- **Exact newest covariance at zero extra cost**: $[\boldsymbol\Lambda^{-1}]_{kk} = (\mathsf R_{kk}^\top\mathsf R_{kk})^{-1}$.
- **Filtering/smoothing interpretation**: Forward elimination of node $j$ is a **Square-Root Information Filter (SRIF)** prediction/update step, and back substitution is a **square-root Rauch–Tung–Striebel (RTS)** smoother backward pass.

---

## 2. Stopping Policies (`configs/estimators/policies.yaml`)

All iterative solvers share one policy state machine (`inference/policies.py`, mirrored identically in `cpp/include/legged/core/policy.hpp`), evaluating steps in posterior standard deviations $n$:

| Policy | Stopping Rule | Failure / Cap Behavior | Used By |
| :--- | :--- | :--- | :--- |
| `converged` | Stop at $n < 10^{-10}$, or at $n < 10^{-6}$ once $n > 0.1\,n_{\mathrm{prev}}$ (rounding floor); max 20 steps | **Guard**: if last step $\ge 10^{-3}\sigma$ or sweep failed, fall back to 1-step filter-like iterate from warm start; mark failed | Hartley InMHE (reference, kernel, Fatrop/acados outer loop) |
| `bloesch` | Same convergence & 20-step cap; from step 2, if a sweep fails or ($n \ge 10^{-3}$ and $n > 0.5\,n_{\mathrm{prev}}$), **retreat** along the previous step ($\alpha = \tfrac12, \tfrac14, \dots$, up to 30 halvings) until Armijo line $J(\mathbf x \boxplus \alpha\delta\mathbf x) \le J(\mathbf x) - 10^{-4}\alpha n^2$ holds | Keep last factorizable iterate | Bloesch MHE (reference, kernel) |
| `p3` *(on-robot)* | Minimum 2 steps; continue while $n > 0.03\sigma$; **hard cap of 4 steps** for bounded real-time latency | Pivot failure, non-finite step, or non-shrinking step $\ge 10^{-6}$ keeps warm start and marks window invalid (step 2 growth allowed if step 3 lands $\le 10^{-3}\sigma$) | C++17 kernel on real hardware / ROS 2 |
| `one_step` | Fixed $k = 1$ step | — | Exact $N = 0$ equivalence check vs. InEKF |

---

## 3. Custom Zero-Allocation C++17 Kernel (`cpp/`)

The production C++17 kernel depends **solely on Eigen** and runs the full MHE step (window, slide, working frame, analytical closed-form factors, QR sweep, and stopping policies) with **zero dynamic memory allocations** in the control loop:

- **Fixed compile-time upper bounds**: Sized by `LEGGED_MAX_CONTACTS` (default 4; set `2` for biped-only builds).
- **Unblocked in-place Householder QR**: Eigen's blocked QR dynamically allocates once reflector count reaches 48 (B1 node matrices reach $66 \times 55$), so `cpp/src/chain_qr.cpp` calls Eigen's unblocked Householder factorization strictly in place. Zero steady-state allocations are continuously verified in CI via `LD_PRELOAD=liblegged_malloc_count.so`.
- **Hartley solved in body-frame increments**: The kernel steps on the right ($\mathbf X \leftarrow \mathbf X\operatorname{Exp}(\mathbf d)$, where $\boldsymbol\delta = \operatorname{Ad}_{\mathbf X}\mathbf d$). Because Gauss–Newton is invariant under per-node linear changes of coordinates, the steps, norms, and fixed point match the reference to rounding — while every transition and kinematic Jacobian becomes **completely pose-independent** (free of world-origin lever arms!):

  $$
  \frac{\partial\mathbf r_j}{\partial\mathbf d_{j+1}} = \mathbf J_r^{-1}(\mathbf r_j), \qquad
  \frac{\partial\mathbf r_j}{\partial\mathbf d_j} = -\mathbf J_l^{-1}(\mathbf r_j)\boldsymbol\Phi^{\mathrm L}_g, \qquad
  \frac{\partial\mathbf r_j}{\partial\delta\boldsymbol\theta_j} = -\mathbf J_l^{-1}(\mathbf r_j)\mathbf B_j, \qquad
  \frac{\partial\mathbf e^{\mathrm y}_{i,j}}{\partial\mathbf d_j} = \big[-[\mathbf h_{i,j}]_\times\ \ \mathbf 0\ \ \mathbb I_3\ \ \cdots\ -\mathbb I_3\ \cdots\big].
  $$

  Moreover, storing the arrival whitener as $\tilde{\mathbf W}_0 = \mathbf W_0\mathbf S_0\operatorname{blockDiag}(\operatorname{Ad}_{\mathbf X^{\mathrm a}}, \mathbb I_6)\mathbf S_0^\top$ makes $\tilde{\mathbf W}_0$ strictly invariant under working-frame translations.
- **Block-structured whitening**: Exploits diagonal structure — Bloesch whitens with three $3\times 3$ blocks on $(p_a, v_a, b_{a,a})$, one $6\times 6$ block on $(\theta, b_\omega)$, and scalars on feet; Hartley whitens with one $15\times 15$ base-and-bias block and scalars $(s_{i,j}\sigma_c^2\delta t)^{-1/2}$ on feet.
- **Fast $\mathbf Q^{\mathrm L}_j$ series**: Sums the Lyapunov series $\mathbf Q^{\mathrm L}_j = \sum_{q\ge 0}\frac{\delta t^{q+1}}{(q+1)!}\mathcal L^q[\mathbf Q_c]$ ($\mathcal L[\mathbf Y] = \mathbf A^{\mathrm L}\mathbf Y + \mathbf Y(\mathbf A^{\mathrm L})^\top$) until two consecutive terms drop below $10^{-17}$ in scaled coordinates (6–8 terms at rest), falling back to Van Loan exponentiation only for $\lVert\hat{\boldsymbol\omega}\rVert\delta t \ge 1$.

::::{dropdown} Derivation of body-increment Jacobians in the C++ kernel
Multiply the left-increment Jacobians of {doc}`hartley_inmhe` on the right by $\operatorname{Ad}_{\mathbf X}$:
- On $\mathbf d_{j+1}$: $\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\pi\mathbf X_{j+1}}^{-1}\operatorname{Ad}_{\pi\mathbf X_{j+1}} = \mathbf J_r^{-1}(\mathbf r_j)$.
- On $\mathbf d_j$: Using $f_j(\mathbf X\operatorname{Exp}(\mathbf d)) = f_j(\mathbf X)\operatorname{Exp}(\boldsymbol\Phi^{\mathrm L}_g\mathbf d)$ with $\boldsymbol\Phi^{\mathrm L}_g = \operatorname{Ad}_{\mathbf F_j}^{-1}\boldsymbol\Phi_g\operatorname{Ad}_{\mathbf X_j}$ and $(\pi\mathbf X_{j+1})^{-1}\mathbf F_j = \operatorname{Exp}(-\mathbf r_j)$ gives $-\mathbf J_r^{-1}(\mathbf r_j)\operatorname{Ad}_{\operatorname{Exp}(\mathbf r_j)}^{-1}\boldsymbol\Phi^{\mathrm L}_g = -\mathbf J_l^{-1}(\mathbf r_j)\boldsymbol\Phi^{\mathrm L}_g$.
- On kinematics: $[\mathbf 0\ \mathbf 0\ \mathbf R^\top \cdots -\mathbf R^\top]\operatorname{Ad}_{\mathbf X}$ yields attitude column $\mathbf R^\top[\mathbf p_b - \mathbf p_{c_i}]_\times\mathbf R = -[\mathbf h_i]_\times$ and $\pm\mathbb I_3$ on position and foot.
- On arrival: $\mathbf W_0\mathbf S_0\operatorname{Ad}_{\mathbf X_s} = (\mathbf W_0\mathbf S_0\operatorname{Ad}_{\mathbf X^{\mathrm a}})\operatorname{Ad}_{(\mathbf X^{\mathrm a})^{-1}\mathbf X_s}$; under translation $\mathbf G$, $\mathbf W_0 \mapsto \mathbf W_0\operatorname{Ad}_{\mathbf G}^{-1}$ and $\mathbf X^{\mathrm a} \mapsto \mathbf G\mathbf X^{\mathrm a}$, leaving $\tilde{\mathbf W}_0$ unchanged.
::::

---

## 4. Optimal Control Reformulation ("Form B") for Fatrop & acados

To benchmark against general-purpose OCP solvers — **Fatrop** {cite}`vanroye2023fatrop` (via CasADi {cite}`andersson2019casadi`) and **acados** {cite}`verschueren2022acados` (with HPIPM {cite}`frison2020hpipm`) — both windows are transcribed into a unified staged OCP over curvature-scaled increments $\mathbf z_l$ ("Form B", `src/legged_estimation/problems/symbolic.py`):

$$
\mathbf x_l = \bar{\mathbf x}_l \boxplus (\mathbf s_l \circ \mathbf z_l),
\qquad
\mathbf z_{l+1} = \mathbf v_l,
\qquad
\min_{\mathbf z, \mathbf v}\ \sum_{l=0}^{N}\tfrac12\lVert\mathbf y_l\rVert^2,
$$

where the trivial dynamics $\mathbf z_{l+1} = \mathbf v_l$ merely connect consecutive stages while all arrival, transition, and kinematic residuals live inside the whitened stage outputs $\mathbf y_l$ (unit weight, zero reference, free initial node).

- **Fixed shapes for Hartley**: Every node carries $m$ fixed contact slots with a binary mask; inactive slots hold placeholders with zero transition/kinematic weights and a unit residual on their own increment so their increments stay zero.
- **Curvature scaling $\mathbf s_l$**: Coordinates are scaled by the diagonal of the initial Gauss–Newton matrix ($(\mathbf s_l)_r = (\boldsymbol\Lambda_{ll})_{rr}^{-1/2}$ per node for Hartley; median across nodes for Bloesch), putting solver tolerances, pivots, and inertia regularization in uniform posterior units. Hartley's window is also translated to its oldest base before calling Fatrop or acados.
- **Bloesch vs. Hartley handling**:
  - **Bloesch** is solved directly as a single nonlinear OCP in the chart of the warm start — Fatrop runs interior-point Newton with CasADi's exact Hessian + filter line search (tol $10^{-8}$, max 50 iters); acados runs full-step GN SQP (tol $10^{-5}$, max 20 iters).
  - **Hartley** has no scalar objective and its first-estimate arrival condition does not survive a change of chart. Both Fatrop and acados therefore run inside a shared **outer Gauss–Newton loop** (`inference/gn_loop.py`), solving one linearized QP (Fatrop) or one zero-tolerance SQP step (acados) from zero increments and zero multipliers per Gauss–Newton iteration, governed by the `converged` policy.
