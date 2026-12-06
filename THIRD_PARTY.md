# Third-Party Material and Dataset Notices

This repository is distributed under the root [BSD-3-Clause](LICENSE) license except where a subtree carries its own upstream notice.

- **`robots/b1/`**: Unitree B1 URDF, MJCF, and meshes carry their upstream BSD-3-Clause license; see `robots/b1/LICENSE`.
- **`robots/g1_29dof/`**: Unitree G1 29-DoF description derived from upstream `unitree_description` (BSD-3-Clause); see `robots/g1_29dof/SOURCE.md` and `robots/g1_29dof/package.xml`.
- **`datasets/b1/`**: Unitree B1 hardware log with motion capture recorded and released by the author; see `datasets/b1/SOURCE.md`.
- **BeyondMimic G1 Evaluation Benchmark**: Referenced for humanoid validation metrics and plots (`docs/source/results/g1.md`, `docs/figures/readme/g1_*`). Original BeyondMimic ROS 2 bags and OptiTrack takes are **not redistributed** in this repository and may be imported locally via `scripts/import_takes.py`.
- **External Dependencies**: Eigen, Pinocchio, CasADi, Fatrop, acados, JAX, NumPy, SciPy, nanobind, and scikit-build-core are external dependencies governed by their respective licenses and are not relicensed here.
