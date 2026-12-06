# Differentiating EKF & MHE in JAX

Evaluating gradients through tens of thousands of nonlinear Lie-group estimation steps requires exact float64 arithmetic and carefully chosen differentiation modes. `src/legged_estimation/differentiable/` implements full **JAX twins** of both Kalman filters (`bloesch_ekf.py`, `hartley_inekf.py`) and both sliding-window MHEs (`mhe.py`, `window.py`, `bloesch_window.py`, `hartley_window.py`), verified to match the NumPy and C++17 implementations to floating-point rounding (`tests/differentiable/`).

---

## 1. Differentiating the EKF Twins: Forward-Mode AD (`jax.jvp`)

A filter trajectory over Unitree B1's training trot spans ~19,400 time steps, producing a residual vector $\mathbf r(\boldsymbol\phi) \in \mathbb R^m$ with $m \approx 82{,}500$ scalar entries, while the gauge-free parameter vector $\boldsymbol\phi \in \mathbb R^q$ has only $q = 10$ (Hartley) or $q = 12$ (Bloesch) coordinates.

### Why Forward-Mode Beats Reverse-Mode for Levenberg–Marquardt

Levenberg–Marquardt requires the full tall Jacobian $\mathbf J = \partial\mathbf r / \partial\boldsymbol\phi \in \mathbb R^{m \times q}$ (not just the scalar gradient $\nabla L = \mathbf J^\top \mathbf r / m$):

- **Forward-mode AD (`jax.jvp`)** propagates $q$ tangent vectors forward alongside the primal `jax.lax.scan` loop in **$O(q)$ passes and $O(1)$ memory** — no storing intermediate state/covariance tapes across 19,400 steps!
- **Reverse-mode AD (`jax.grad`)** would need $m \approx 82{,}500$ backward passes to build $\mathbf J$. Reverse mode (with `jax.checkpoint` on Hartley's scan) is therefore used only for single-scalar diagnostics, such as verifying the common-scale invariance check at $\boldsymbol\phi = \mathbf 0$ or comparing $\nabla L_{\mathrm{EKF}}$ against $\nabla L_{\mathrm{MHE}}$.

### Parallel Column Sharding Across CPU Workers (`JacobianPool`)

Because a single sequential scan cannot saturate multi-core CPUs (and single-process `jax.pmap` over host CPU devices proved slower in benchmarks — 17 s vs. 10 s on 20 s of B1), `differentiable/parallel.py` spawns **`JacobianPool`** with $W$ independent worker processes (default $W = 5$ on multi-core machines):

1. Processes are created via `multiprocessing.get_context("spawn")` (never `fork`, which corrupts XLA's thread runtime) and pinned to distinct CPU cores via `sched_setaffinity`.
2. The $q$ identity tangent directions are partitioned evenly across workers (`np.array_split`, e.g., 2 columns per worker for $q = 10, W = 5$).
3. Each worker compiles one JIT function `jax.vmap(lambda v: jax.jvp(f, (phi,), (v,)), out_axes=(None, 0))` sharing a **single primal rollout** across its assigned columns, persisting compiled XLA binaries in `build/jax-cache/`.
4. Worker 0 returns both $\mathbf r$ and its columns of $\mathbf J$; workers $1 \dots W-1$ return only their Jacobian columns. On B1, this cuts EKF Jacobian wall time from **25 s (single process) to 8.5 s (5 workers)**.

---

## 2. Differentiating the MHE Twins: Implicit Function Theorem (IFT)

Differentiating directly through an unrolled Gauss–Newton `while_loop` inside every sliding window is both slow and memory-intensive, and couples derivatives to warm-start artifacts. Instead, `differentiable/window.py` registers a custom forward-mode rule (`@jax.custom_jvp` in `implicit_solve`) that differentiates each window's **fixed-point solution** analytically via the **Implicit Function Theorem (IFT)** — completely independent of how many solver iterations reached the solution.

### 2.1 The Window Fixed-Point System

Parameterize states around the converged window solution $\mathbf x^\star_{s:k}$ by increments $\mathbf x = \mathbf x^\star \boxplus \boldsymbol\delta$. Every converged window satisfies the first-order optimality / fixed-point condition (`window.gradient`):

$$
\mathbf F(\boldsymbol\delta, \mathbf w) = \sum_{f} \mathbf A_f(\boldsymbol\delta, \mathbf w)^\top \mathbf W_f(\mathbf w)^\top \mathbf W_f(\mathbf w)\,\mathbf r_f(\boldsymbol\delta) + \mathbf A_0(\boldsymbol\delta, \mathbf w)^\top \mathbf e^0(\boldsymbol\delta, \mathbf w) = \mathbf 0 \qquad \text{at } \boldsymbol\delta = \mathbf 0 ,
$$

where $\mathbf w$ collects all window data carrying parameter dependence: the frozen transition whiteners $\mathbf W^{\mathrm f}_j$, kinematic whiteners $\mathbf W^{\mathrm y}_j$, arrival cost $(\mathbf x^{\mathrm a}, \mathbf W_0, \mathbf c_0)$, and working-frame origin. Differentiating $\mathbf F(\boldsymbol\delta^\star(\mathbf w), \mathbf w) = \mathbf 0$ along any tangent direction $\dot{\mathbf w}$ yields the exact linear system for the solution's increment tangent $\mathbf T = \dot{\boldsymbol\delta}^\star \in \mathbb R^{L\cdot d}$:

$$
\mathbf J\,\mathbf T = -\frac{\partial\mathbf F}{\partial\mathbf w}\,\dot{\mathbf w},
\qquad
\mathbf J = \frac{\partial\mathbf F}{\partial\boldsymbol\delta}\bigg|_{\boldsymbol\delta = \mathbf 0}.
$$

Once $\mathbf T$ is solved, pushing it through the retraction tangent $\dot{\mathbf x}^\star = \mathrm d(\mathbf x^\star \boxplus \boldsymbol\delta)/\mathrm d\boldsymbol\delta\big|_{\mathbf 0}\,\mathbf T$ gives the exact manifold/group tangent of all window states, while the window's data pass through with their own tangents $\dot{\mathbf w}$.

### 2.2 Structural Asymmetry: Bloesch vs. Hartley

| Window Family | Structure of $\mathbf J = \partial\mathbf F/\partial\boldsymbol\delta$ | Implication for Linear Solver |
| :--- | :--- | :--- |
| **Bloesch MHE** | Exact Hessian $\nabla^2 J = \mathbf A^\top\mathbf A + \sum_l e_l\nabla^2 e_l$ | Symmetric positive definite at any strict minimum |
| **Hartley InMHE** | **Asymmetric** (arrival keeps anchor Jacobian $\mathbf W_0\mathbf S_0$ while $\mathbf e^0$ follows $\mathbf x_s$; chart change $\mathbf J_l^{-1}$ enters non-arrival factors) | Solver **must not assume symmetry** |

### 2.3 Two Implicit Linear Solvers (`window.implicit_tangent`)

Because the condition number of $\mathbf J$ scales as the square of the chain-QR condition number ($\kappa(\mathbf J) \approx 7\times 10^{10}$ at 200 Hz!), naive dense solves lose accuracy. `window.py` implements two high-precision solvers:

::::{tab-set}

:::{tab-item} Matrix-Free QR-Preconditioned Iteration (Default for Training)
Never assembles the dense $(Ld)\times(Ld)$ matrix $\mathbf J$! Instead, it reuses the chain-QR factor $\boldsymbol\Lambda = \mathsf R^\top\mathsf R$ already computed at $\mathbf x^\star$ as a preconditioner for fixed-point Richardson iteration:

$$
\mathbf T^{(t+1)} = \mathbf T^{(t)} - \boldsymbol\Lambda^{-1}\!\left(\mathbf J\,\mathbf T^{(t)} + \frac{\partial\mathbf F}{\partial\mathbf w}\,\dot{\mathbf w}\right), \qquad \mathbf T^{(0)} = \mathbf 0 .
$$

- Each matrix–vector product $\mathbf J\,\mathbf T^{(t)}$ costs a **single JVP** of `gradient(retract(w_star, delta))`.
- Applying $\boldsymbol\Lambda^{-1}$ (`window.solve_normal`) is one $O(N)$ forward sweep through $\mathsf R^\top$ followed by one backward sweep through $\mathsf R$ — zero matrix inversions and no condition-number squaring.
- **Mathematical insight**: Because $\mathbf J = \boldsymbol\Lambda + \mathbf E_{\mathrm{res}}$ where $\mathbf E_{\mathrm{res}}$ is proportional to small residuals, $\mathbf I - \boldsymbol\Lambda^{-1}\mathbf J$ is identically the contraction operator of Gauss–Newton itself! Five sweeps (`iterations=5`) converge to machine precision.
:::

:::{tab-item} Direct Scaled LU + Iterative Refinement (Reference Verification)
Assembles $\mathbf J$ densely via `jax.jacfwd` (placing $1$ on diagonals of inactive Hartley contact slots), applies symmetric **Jacobi diagonal scaling** $s_i = |J_{ii}|^{-1/2}$ to equilibrate the $10^{10}$ condition number, factors $\mathbf S\mathbf J\mathbf S$ via LU, solves $\mathbf T_0 = -\mathbf S(\mathbf S\mathbf J\mathbf S)^{-1}\mathbf S\,\mathrm{rhs}$, and executes **one step of iterative refinement** using the exact JVP residual $\mathbf r = \mathbf J\mathbf T_0 + \mathrm{rhs}$:

$$
\mathbf T = \mathbf T_0 - \mathbf S(\mathbf S\mathbf J\mathbf S)^{-1}\mathbf S\,\mathbf r .
$$
:::
::::

### 2.4 Total Derivative Across Window Slides, Frozen Whiteners & Ghost Pivots

Crucially, differentiating a full MHE trajectory over 19,400 samples is **not** merely differentiating isolated windows:
1. Every window's **arrival cost** $(\mathbf x^{\mathrm a}, \mathbf W_0, \mathbf c_0)$ comes from QR-marginalizing the previous window's solution, so $\dot{\mathbf W}_0, \dot{\mathbf c}_0, \dot{\mathbf x}^{\mathrm a}$ depend on all prior windows!
2. Every **transition whitener** $\mathbf W^{\mathrm f}_j$ was evaluated at an earlier solved state $\mathbf x^\star_j$ (through its gyro bias), so $\dot{\mathbf W}^{\mathrm f}_j$ depends on both $\dot{\boldsymbol\theta}$ and $\dot{\mathbf x}^\star_j$!
3. Hartley's **30 m working-frame origin** $\mathbf o$ carries its own tangent $\dot{\mathbf o}$ whenever a recentre triggers!

`differentiable/mhe.py` computes the **exact total derivative of the entire run** by carrying the full window pytree tangent (`t_floats`) forward sample by sample inside a JIT-compiled `jax.vmap(jax.jvp)` over all $q$ parameter directions simultaneously:
- Because XLA compiles each window-step function once per window size $L \in \{1, \dots, N+1\}$ (avoiding unrolling 19,400 steps into a multi-GB graph), vectorizing all $q = 10$–$12$ tangents together in **one worker process** (`MHE_WORKERS = 1`) adds barely ~10% overhead over a single direction (`47.5 ms/step` for 10 Hartley directions vs. `43.9 ms/step` for 1; `23.4 ms/step` for 12 Bloesch directions vs. `20.4 ms/step` for 1).
- **Ghost unit rows for QR differentiability (`window.chain_qr`)**: Backward-mode and forward-mode derivatives of QR divide by diagonal pivots. In Hartley's window, an untouched contact slot on node $j+1$ would produce a zero pivot in node $j$'s QR. `chain_qr` inserts a temporary **ghost identity row** on untouched columns before QR (decoupling them orthogonally without changing any active entry) and zeroes them back out of the carried rows afterwards — guaranteeing finite, exact derivatives across every contact transition.
- **Validity audit (`unsettled`)**: IFT holds strictly at a fixed point ($\mathbf F = \mathbf 0$). If any window hits the iteration cap or fails before reaching `policy.floor`, `mhe_columns` increments an `unsettled` counter logged at every LM evaluation. Across all B1 calibration runs, **0 windows** were unsettled.

---

## 3. Verification & EKF–MHE Gradient Alignment

Both analytical derivatives are verified independently against unrolled solver differentiation and central finite differences of the NumPy/C++ estimators (`tests/differentiable/test_mhe.py`, `test_window.py`, `test_training.py`):

- **IFT vs. unrolled forward-mode AD**: agrees to **$10^{-9}$** on synthetic trajectories.
- **IFT vs. central differences of NumPy MHE** on the first 10 s of Unitree B1: loss gradient agrees to **$1.7\times 10^{-8}$** (before tuning) and **$4.7\times 10^{-8}$** (calibrated) relative to the largest entry.

### EKF Gradient vs. MHE Gradient

Because an MHE's newest state is its model's EKF relinearized across the last $N = 10$ steps under the exact same physics, noise, and GMO contacts, their losses are nearly identical functions of $\boldsymbol\theta$:

- **Hartley ($SE_{2+m}(3)$)**: Because the invariant error dynamics are nearly linear, the EKF and MHE loss gradients align to a cosine similarity of **0.99999998** at both bad initializations and **0.999** at the optimum — reaching the **exact same noise** (`loss 5.17961` vs. `5.17969`), while EKF calibration runs ~50× faster (1–11 min vs. 3–6 h).
- **Bloesch**: Gradients align strongly along the optimization path (`0.9999998` from `pretuning`, `0.996` from `trust_imu`), but separate near convergence (`0.2%` loss gap) because Bloesch MHE relinearizes its non-invariant model across the window whereas Bloesch OC-EKF keeps its first-estimate linearization points.

Full numerical tables comparing both gradients appear in {doc}`../results/calibration`.
