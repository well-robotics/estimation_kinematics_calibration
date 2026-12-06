# Source of this model

An unmodified copy of BeyondMimic's `unitree_description` 0.3.2 `g1_29dof` model; `robot.yaml`, `estimation.yaml` and
this file are this repository's own, and the rest is the copy. A change to the model is an edit here, recorded below
with the new sum.

| | |
| --- | --- |
| source | `https://storage.googleapis.com/qiayuanl_robot_descriptions/unitree_description.tar.gz` (SHA-256 `b514bc9ddd1039c29a0e6feea9f57f1503f6657d07d97a4ef8a7b11fbebe6674`) |
| date | 2026-11-06 |
| check | `cd robots/g1_29dof && sha256sum --strict -c SOURCE.sha256`: 72 of 72 OK |
| what it is | BeyondMimic's `unitree_description` 0.3.2 (2025-06-10, Qiayuan Liao; the G1 models are Unitree's): `mjcf/g1.xml`, `urdf/g1/`, `meshes/g1/`, `package.xml`, `CHANGELOG.rst` |
| licence | BSD, per `package.xml` |

SuperMimic's edits to the tarball's files, as its `index.md` records them: in `urdf/g1/main.urdf`, 35 mesh paths
`package://unitree_description/meshes/g1/...` became `../../meshes/g1/...`; in `mjcf/g1.xml`, the left foot's capsules
1, 2 and 6 were made equal to the right foot's and the URDF's, and three duplicated visual geoms were removed. Bodies,
inertias, joints and sensors are unchanged.

The estimators read `urdf/g1/main.urdf` only (`robot.yaml`). It equals the `/robot_description` of every BeyondMimic bag
in every joint's placement; only the torso's inertia differs, as the bags' description merges a lidar and a camera into
it (7.889 against 7.817 kg; `tests/robot_data/test_g1.py`, `datasets/g1_walk/robot_description.urdf`).

## Edits here

None: every file is as copied (`SOURCE.sha256`), the IMU frame at the vendor's `imu_in_pelvis_joint` rpy `0 0 0`.
The unit the BeyondMimic bags were recorded on has its IMU mounted 2.017 deg from it, -1.310 about B's x and 1.534
about its y (the smallest rotation that takes the specific force at rest onto the soles' normal; `scripts/g1_check.py
audit g1_walk`: at rest over 50.0 to 58.5 s both soles' normals agree to 0.20 deg and the specific force is 2.02 deg
from them). That is the unit's, not the description's: each BeyondMimic `dataset.yaml` sets it,
`overrides.imu.mounting_rpy_rad` `[-0.0228585694737, 0.0267719215062, -0.000923111872717]`, and the models turn the
IMU frame by it (`robot/kinematics.py` `urdf_model`). It is the mounting or a floor tilt of the same size under the one standing
window; a second still window at another heading would tell the two apart.
