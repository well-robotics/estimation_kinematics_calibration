# Installation

`legged_estimation` ships as a Python 3.12 research package coupled with a zero-allocation C++17 Gauss–Newton extension (`_gn`), optional JAX CPU float64 twins for differentiable calibration, and standalone C++17 / ROS 2 Jazzy deployment packages under `deploy/`.

## 1. Clone and Pull Bundled Dataset

The Unitree B1 216 s hardware trot dataset (`datasets/b1/`) and documentation figures are stored via Git LFS:

```bash
git clone https://github.com/denglinc/legged_estimation.git
cd legged_estimation
git lfs install --local && git lfs pull
```

## 2. Create the Conda / Mamba Environment

`pinocchio` (with `pinocchio.casadi`) and `casadi` are installed from `conda-forge` via `environment.yml`:

```bash
mamba env create -f environment.yml
conda activate legged
```

## 3. Build the Package and C++17 Gauss–Newton Kernel

```bash
pip install --no-build-isolation --no-deps -e .
```

:::{tip}
By default, CMake compiles the C++17 Gauss–Newton kernel with `-march=native` for maximum throughput on the host CPU. For portable binaries or cross-compilation (e.g., onboard ARM64 compute units), disable native tuning:

```bash
CMAKE_ARGS="-DLEGGED_NATIVE_ARCH=OFF" pip install --no-build-isolation --no-deps -e .
```
:::

## 4. Optional Dependencies

::::{tab-set}

:::{tab-item} JAX Calibration (CPU float64)
Required for `scripts/train.py` and `tests/differentiable/`:

```bash
pip install --no-deps jax==0.12.0.1 jaxlib==0.12.0.1 ml_dtypes==0.6.0 opt_einsum==3.4.0
```
:::

:::{tab-item} Standalone C++17 Kernel Only
Builds `cpp/` as an Eigen-only static library (`legged_gn`) with zero Python dependencies:

```bash
cmake -S . -B build/robot -DLEGGED_BUILD_PYTHON=OFF -DLEGGED_NATIVE_ARCH=OFF
cmake --build build/robot -j
cmake --install build/robot --prefix <prefix>
```
:::

:::{tab-item} Standalone C++17 Online Stack
Builds `deploy/online_core/` (requires Eigen 3.4+, Pinocchio 3/4+, `yaml-cpp`, no ROS):

```bash
cmake -S deploy/online_core -B build/online -DCMAKE_BUILD_TYPE=Release
cmake --build build/online -j
ctest --test-dir build/online --output-on-failure
```
:::

:::{tab-item} Documentation Site
Build this documentation locally with Sphinx:

```bash
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```
:::
::::

## 5. Verify the Installation

Run the multi-process test runner (`scripts/check.py` isolates each native solver backend in its own process to prevent `libblasfeo` SONAME collisions between CasADi/Fatrop and acados):

```bash
# Fast core + C++ GN kernel tests
python scripts/check.py --only core,gn

# Include Fatrop and JAX differentiable twin tests
python scripts/check.py --only core,gn,fatrop,jax
```
