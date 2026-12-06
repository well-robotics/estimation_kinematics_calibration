# Source of this snapshot

This directory is an exact copy of the B1 dataset of CAEKF, made once and never edited. A change to the data gets a new
dataset directory (a new version), so results made from this one stay reproducible. Only `dataset.yaml` and this file
belong to this repository; everything else is the snapshot.

| | |
| --- | --- |
| source | Author's own Unitree B1 quadruped recording with OptiTrack motion capture truth (copied once into `datasets/b1/`) |
| licence | BSD-3-Clause (see repository root `LICENSE`; Unitree's model files in `robot/` carry `robot/LICENSE`, BSD-3-Clause) |
| date | 2026-10-31 |
| check | `cd datasets/b1 && sha256sum --strict -c MANIFEST.sha256`: 76 of 76 OK, exit 0 |
| contents | 77 regular files (the 76 of the manifest and the manifest itself), no symlinks, 116,758,429 bytes (111.35 MiB) |
| MANIFEST.sha256 | sha256 `4e13ba0b6bb47667dd14620ff8fe4c2a3134dad117e2705bbe2f550d462557ba` |

`README.md` is the dataset's own description. It refers to the folder as `data_use/`; here it is `datasets/b1/`.

Its `foot_force` is the robot's own reading, whatever the README and the array's attrs call it ("foot force sensor
readings"): an int16 `footForce[4]` (or `footForceEst[4]`) of the B1 SDK's `LowState` (v3.8.3), both documented only
as "reserve", and the B1's specification lists no foot force sensor (the user, 2026-11-05). Its numbers point to the
firmware's estimate from the motor torques: at steps 40708 to 40715 FL lifts, its calf motor gives -204.8 N m, the
log's only torque beyond the URDF's 140 N m limit, and the reading falls to -886; over the posture motions, steps
38625 to 39410, the four readings sum to 908 N, 38 to 40% above standing, as an estimate from the torques does. No
estimate from q, q_dot and tau reproduces it: the best leaves 36 to 45 N rms in the trot. No estimator here reads it. LegBiCal's `b1.npz` numbers the same samples 99 steps later.
The `urdf` and `mjcf` paths in `b1.zarr/.zattrs` point into this snapshot's `robot/`; the estimators do not use them.
Their robot model is `robots/b1/`, whose `robot.yaml` is authoritative.
