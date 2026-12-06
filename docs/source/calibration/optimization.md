# Trust-Region LM, Multi-Take Training & CLI Guide

This page details the outer-level **trust-region Levenberg–Marquardt (LM)** optimizer (`differentiable/optimize.py`), multi-take batch calibration for Unitree G1 (`differentiable/takes.py`), and the complete `scripts/train.py` CLI workflow.

---

## 1. Trust-Region Levenberg–Marquardt (`optimize.lm`)

Given residuals $\mathbf r(\boldsymbol\phi) \in \mathbb R^m$ and exact Jacobian $\mathbf J(\boldsymbol\phi) \in \mathbb R^{m\times q}$ in gauge-orthogonal log-variance coordinates, each outer iteration minimizes the local Gauss–Newton quadratic model inside a **Euclidean trust ball** of radius $\rho$ {cite}`more1978levenberg`:

$$
\min_{\lVert\boldsymbol\Delta\rVert_2 \le \rho}\ \frac{1}{2}\big\lVert\mathbf r + \mathbf J\boldsymbol\Delta\big\rVert_2^2
\quad\Longleftrightarrow\quad
\big(\mathbf H + \lambda\mathbb I\big)\boldsymbol\Delta(\lambda) = -\mathbf g,
\qquad
\lambda \ge 0,\quad \lambda(\lVert\boldsymbol\Delta\rVert_2 - \rho) = 0,
$$
where $\mathbf H = \mathbf J^\top\mathbf J$ and $\mathbf g = \mathbf J^\top\mathbf r$.

### Exact Spectral Trust-Region Subproblem (`optimize.trust_step`)

Because $q \le 12$, the symmetric positive semi-definite matrix $\mathbf H \in \mathbb R^{q\times q}$ is eigendecomposed directly ($\mathbf H = \mathbf V\operatorname{diag}(\mathbf w)\mathbf V^\top$, $w_i \leftarrow \max(w_i, 0)$, $\mathbf b = \mathbf V^\top\mathbf g$), giving every trial damping step in closed form:

$$
\boldsymbol\Delta(\lambda) = -\mathbf V\,\operatorname{diag}\!\left(\frac{1}{w_i + \lambda}\right)\mathbf b .
$$

1. **Interior Gauss–Newton step**: Evaluate $\boldsymbol\Delta(\lambda_{\mathrm{floor}})$ with $\lambda_{\mathrm{floor}} = 10^{-14}\max(w_{\max}, 10^{-300})$. If $\lVert\boldsymbol\Delta(\lambda_{\mathrm{floor}})\rVert \le \rho$, accept it with $\lambda = 0$.
2. **Boundary step**: Otherwise $\lVert\boldsymbol\Delta(\lambda)\rVert$ is strictly decreasing in $\lambda > 0$. A 100-step bisection on $\log\lambda \in \big[\log\lambda_{\mathrm{floor}},\ \log(\max(\lVert\mathbf g\rVert/\rho, 2\lambda_{\mathrm{floor}}))\big]$ locates the exact boundary solution $\lVert\boldsymbol\Delta(\lambda)\rVert = \rho$.

### Trust-Radius Update, Safety Cap & Stopping Rules

At each trial point $\boldsymbol\phi + \boldsymbol\Delta$, the optimizer computes the gain ratio between actual loss reduction and predicted model decrease $\Delta L_{\mathrm{pred}} = -(\mathbf g^\top\boldsymbol\Delta + \tfrac12\boldsymbol\Delta^\top\mathbf H\boldsymbol\Delta)/m$:

$$
r_{\mathrm{gain}} = \frac{L(\boldsymbol\phi) - L(\boldsymbol\phi + \boldsymbol\Delta)}{\max(\Delta L_{\mathrm{pred}},\ 10^{-300})} .
$$

- **Non-finite or non-decreasing trial** ($L_{\mathrm{trial}} \ge L$ or `NaN`/`Inf`): Rejected immediately; radius shrinks to $\rho \leftarrow 0.25\lVert\boldsymbol\Delta\rVert$.
- **Poor model agreement** ($r_{\mathrm{gain}} < 0.25$): $\rho \leftarrow 0.25\lVert\boldsymbol\Delta\rVert$.
- **Strong agreement on boundary** ($r_{\mathrm{gain}} > 0.75$ and $\lVert\boldsymbol\Delta\rVert > 0.99\rho$): Expand $\rho \leftarrow \min(2\rho,\ \rho_{\max})$ with **hard safety cap $\rho_{\max} = 2.0$** (initial $\rho_0 = 1.0$). Bounding $\lVert\Delta\boldsymbol\theta\rVert \le 2.0$ ensures no single step changes any variance by more than $e^2 \approx 7.4\times$, keeping filters and MHE windows strictly inside their numerically well-conditioned region.
- **Trial-Jacobian reuse (`trial_jacobian=True`)**: When running on worker pools (`JacobianPool` / `MhePool`), each trial evaluates $(\mathbf r, \mathbf J)$ together so accepted steps reuse $\mathbf J_{\mathrm{trial}}$ directly — eliminating one full pass per iteration at virtually zero extra cost.
- **Termination**: Stops when relative decrease $(L - L_{\mathrm{trial}})/L < 10^{-6}$, when the loss drops by less than $5\times 10^{-4}$ over 3 consecutive accepted steps (`STALL = (3, 5e-4)`), when $\rho < 10^{-8}$, or after `max_iterations = 60` accepted steps.

:::{warning}
**Two Textbook Choices Deliberately Avoided:**
1. **No Marquardt diagonal scaling ($\mathbf D = \operatorname{diag}(\mathbf J^\top\mathbf J)$)**: Weakly identifiable parameters (such as bias random walks, whose Jacobian singular values are $\sim 10^{-3}\sigma_{\max}$) have tiny diagonal entries in $\mathbf J^\top\mathbf J$. Scaling by $\mathbf D$ applies the *least* damping to those ill-conditioned directions, causing their unidentifiable step to blow up and consume the entire trust radius. Unscaled spherical damping $\lambda\mathbb I$ naturally damps unobservable directions toward zero while taking full Gauss–Newton steps along observable ones.
2. **No L-BFGS-B**: Unbounded quasi-Newton line searches step by 20–227 in log-space from bad starts (`trust_imu`), hitting non-finite filter covariance crashes and stalling early; even from `pretuning`, L-BFGS-B pushes unidentifiable variances down to $10^{-31}$ where MHE windows fail to converge (see {doc}`../results/calibration`).
:::

---

## 2. Multi-Take Batch Calibration on Unitree G1 (`differentiable/takes.py`)

Unlike Unitree B1's single 216 s trot log, Unitree G1's motion-capture supervision consists of **42 short takes** (4–27 s each: standing followed by a 2–9 s dynamic skill, split in `configs/g1_takes.yaml` into **27 training takes** and **15 held-out takes**).

### Zero-$\delta t$ Padding for Single-Kernel `jax.vmap`

To differentiate all 27 takes in **one compiled XLA kernel** without recompiling for 27 different sequence lengths, `takes.pad` pads every take at its tail to the length of the longest take using **exact no-op steps**:

- `dt = 0.0`, `a = 0`, `w = 0` → discrete transition is identically $\mathbb I$ and process noise $\mathbf Q = \mathbf 0$ in both Bloesch and Hartley models;
- `stance = False`, `kin_use = False`, `correct = remove = add = False`, `in_state` held, `slip_scale = 1.0` → no kinematic update or contact switch executes.

Thus every padded step leaves the mean and covariance **bit-for-bit identical** to the last real sample (`tests/differentiable/test_takes.py`), and `takes.residuals` slices each take's scored rows up to its true length $n_i$.

### Per-Take RMS Normalization & Adoption Gate

1. **Initialization & held parameters**: Starts from Unitree B1's calibrated noise with `sigma2_bw` and `sigma2_ba` held fixed (`TAKES_FIXED`), because seconds-long clips cannot resolve bias random-walk drifts.
2. **Balanced take weighting**: At $\boldsymbol\theta_0$, each take $i$'s unweighted residual RMS $r_{0,i}$ is measured and its residual vector is weighted by $w_i = 1 / r_{0,i}$. Every take contributes equally at step 0, preventing one difficult acrobatic clip from dominating the entire calibration.
3. **NEES scale & strict adoption gate (`export-takes`)**: After LM converges, the common scale $c$ is solved across all 27 training takes concatenated so their combined velocity NEES equals 3. Export into `robots/g1_29dof/estimation.yaml` checks four criteria against B1's noise baseline:
   - Held-out median **skill** velocity RMSE strictly lower,
   - Held-out median **stance** velocity RMSE no higher (overridable only via explicit `--waive stance`, recorded verbatim in `estimation.yaml`),
   - Truth-free **`g1_walk`** and **`g1_run`** height-drift magnitudes no larger,
   - Zero estimator failures on any of the 48 logs.

---

## 3. Complete `scripts/train.py` CLI Workflow

All calibration artifacts are written with full git/config provenance to `results/training/<commit12>/<UTC>-<tag>/` (`history.json`, `evaluation.json`, `errors.npz`, `provenance.json`). XLA caches compiled executables automatically in `build/jax-cache/`.

### Standard Unitree B1 Workflow

```bash
# 1. Calibrate via EKF JAX twin (~1–11 min on 5 workers)
python scripts/train.py fit --family hartley --start pretuning --workers 5
python scripts/train.py fit --family hartley --start trust_imu --workers 5
python scripts/train.py fit --family bloesch --start pretuning --workers 5

# 2. (Optional) Calibrate directly via MHE JAX twin using Implicit Function Theorem (3–6 h)
python scripts/train.py fit-mhe --family hartley --start pretuning --workers 1
python scripts/train.py fit-mhe --family bloesch --start pretuning --workers 1

# 3. Evaluate hand-tuned baseline and calibrated fit (automatically applies NEES bisection scaling)
python scripts/train.py evaluate tuned --family hartley
python scripts/train.py evaluate results/training/<commit>/<fit_dir>

# 4. Verify EKF vs. MHE gradient cosine similarity across starts and fits
python scripts/train.py gradients --family hartley results/training/<commit>/<ekf_fit> results/training/<commit>/<mhe_fit>

# 5. Export calibrated noise into robots/b1/estimation.yaml (only if held-out trot beats hand-tuned)
python scripts/train.py export results/training/<commit>/<fit_eval> results/training/<commit>/<tuned_eval>
```

### Standard Unitree G1 Multi-Take Workflow

```bash
# 1. Batch-calibrate across all 27 G1 training takes from B1's calibrated noise
python scripts/train.py fit-takes --family hartley --workers 5
python scripts/train.py fit-takes --family bloesch --workers 5

# 2. Score B1 baseline and G1 fit across all 42 takes + walk/run height drift (NEES-scaled)
python scripts/train.py evaluate-takes b1 --family hartley --jobs 8
python scripts/train.py evaluate-takes results/training/<commit>/<takes_fit> --jobs 8

# 3. Export into robots/g1_29dof/estimation.yaml (pass --waive stance if adopting over +1 mm/s stance)
python scripts/train.py export-takes <takes_eval> <b1_eval> --waive stance
```

### Subcommand Reference

| Subcommand | Purpose | Key Flags |
| :--- | :--- | :--- |
| `fit` | Trust-region LM on B1 via EKF JAX twin (forward-mode AD) | `--family {hartley,bloesch}`, `--start {pretuning,tuned,trust_imu}`, `--hold <names...>`, `--workers N`, `--iterations 60`, `--stall 3 5e-4` |
| `fit-mhe` | Trust-region LM on B1 via MHE JAX twin (IFT) | `--family`, `--start`, `--workers 1`, `--iterations 60`, `--stall` |
| `evaluate` | Compute NEES scale $c$ and score filter + MHE on B1 train & held-out trot | `<source>` (`pretuning`/`tuned`/`trust_imu` or fit dir), `--family`, `--estimators`, `--jobs 4` |
| `export` | Write NEES-scaled B1 calibration into `robots/b1/estimation.yaml` | `<fit_eval_dir> <tuned_eval_dir>` |
| `gradients` | Compare EKF reverse-mode vs. MHE IFT gradients (loss, cosine, max diff) | `--family`, `<fit_dirs...>`, `--workers 1` |
| `fit-takes` | Multi-take LM across 27 G1 training takes via `jax.vmap` | `--family`, `--workers`, `--iterations 60`, `--stall` |
| `evaluate-takes` | NEES-scale and score all 42 G1 takes + `g1_walk`/`g1_run` drift | `<b1 or fit_dir>`, `--family`, `--jobs 8` |
| `export-takes` | Export G1 noise into `robots/g1_29dof/estimation.yaml` under adoption gates | `<eval_dir> <b1_eval_dir>`, `--waive stance` |
| `report` | Print summary Markdown tables & save JSON bundle from fit/eval directories | `<dirs...> --out <bundle.json>` |
