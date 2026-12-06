# B1 estimator data

A Unitree B1 quadruped recording for developing and debugging state estimators. It contains:

- **Onboard sensors** (`sensor`): IMU, joint encoders, joint velocities, joint torques and foot force sensors, as
  the robot reported them.
- **Ground truth** (`state`): base pose and velocity, foot positions and velocities, foot contact points and contact
  labels, from motion capture and the joint encoders, in the frames of the URDF.

Recording facts:

- One continuous recording: 43200 steps at 200 Hz (dt = 0.005 s), 216 s.
- Every array is aligned at the same step index; `time` starts at 0.
- Motions: standing, trotting at up to about 1.5 m/s, and body posture motions with all four feet down (see
  "Timeline").

The same data is stored twice: as a zarr store and as two CSV files.

## Files

```
data_use/
├── README.md
├── MANIFEST.sha256          sha256 of every file (check with: sha256sum -c MANIFEST.sha256)
├── b1.zarr/                 zarr format 2: one array per quantity, column names and units in the attrs
├── csv/
│   ├── sensor.csv           t + all sensor columns, with a header row
│   └── state.csv            t + all state columns, with a header row
└── robot/
    ├── b1.urdf              official Unitree B1 URDF (unitree_ros), for kinematics and dynamics
    ├── LICENSE              BSD-3-Clause license of the Unitree model files
    └── mjcf/                MuJoCo model built from that URDF: scene.xml (floor + robot), b1.xml, assets/
```

## Quick start

Python, with `zarr` (2.x or 3.x) and `numpy`:

```python
import zarr

root = zarr.open_group("data_use/b1.zarr", mode="r")
sensor = {k: v[:] for k, v in root["data/sensor"].arrays()}   # imu_acc_b, imu_gyro_b, joint_pos, ...
state = {k: v[:] for k, v in root["data/state"].arrays()}     # base_pos_w, base_quat_wxyz, ...
t = root["data/time"][:]
print(root["data/state/foot_pos_w"].attrs["columns"])        # ['FR_x', 'FR_y', 'FR_z', 'FL_x', ...]
```

CSV, with pandas or MATLAB:

```python
import pandas as pd
sensor = pd.read_csv("data_use/csv/sensor.csv")   # columns: t, imu_acc_b_x, ..., joint_pos_FR_hip, ...
state = pd.read_csv("data_use/csv/state.csv")     # columns: t, base_pos_w_x, ..., contact_FR, ...
```

```matlab
sensor = readtable("data_use/csv/sensor.csv");
state  = readtable("data_use/csv/state.csv");
```

The CSV numbers are written losslessly; parsing them gives exactly the zarr values. In the CSV, `contact` is 0/1.

## Contents

T = 43200. All arrays are float64 except `contact` (bool) and `meta/episode_ends` (int64).

### Sensors (`data/sensor/`, CSV `sensor.csv`)

| Array | Shape | Columns | Units | Content |
|---|---|---|---|---|
| `imu_acc_b` | (T, 3) | x, y, z | m/s² | accelerometer specific force in the IMU frame; includes gravity (about +9.68 on z at rest) |
| `imu_gyro_b` | (T, 3) | x, y, z | rad/s | gyro angular rate in the IMU frame |
| `joint_pos` | (T, 12) | FR_hip, FR_thigh, FR_calf, FL_..., RR_..., RL_... | rad | joint encoder angles |
| `joint_vel` | (T, 12) | same | rad/s | onboard joint velocity |
| `joint_tau` | (T, 12) | same | N·m | joint torque reported by the motors |
| `foot_force` | (T, 4) | FR, FL, RR, RL | raw (roughly N) | foot force sensor readings |

### Ground truth (`data/state/`, CSV `state.csv`)

| Array | Shape | Columns | Units | Content |
|---|---|---|---|---|
| `base_pos_w` | (T, 3) | x, y, z | m | base origin in the world |
| `base_quat_wxyz` | (T, 4) | w, x, y, z | 1 | base orientation, body to world |
| `base_linvel_w` | (T, 3) | x, y, z | m/s | base origin velocity, world frame |
| `base_linvel_b` | (T, 3) | x, y, z | m/s | base origin velocity, base frame |
| `base_angvel_b` | (T, 3) | x, y, z | rad/s | base angular velocity, base frame |
| `foot_pos_w` | (T, 12) | FR_x, FR_y, FR_z, FL_..., RR_..., RL_... | m | URDF foot frames (centres of the r = 0.04 m foot spheres) in the world |
| `foot_vel_w` | (T, 12) | same | m/s | velocity of `foot_pos_w` |
| `foot_contact_pos_w` | (T, 12) | same | m | effective ground contact point of each foot in the world |
| `foot_contact_vel_w` | (T, 12) | same | m/s | velocity of `foot_contact_pos_w` |
| `contact` | (T, 4) | FR, FL, RR, RL | bool | stance labels |

### Other

| Item | Content |
|---|---|
| `data/time` | (T,) s, `0.005 · k` |
| `meta/episode_ends` | `[43200]`: one episode |

Root attrs:

- `dt`, `steps`, `frames`, `leg_order`, `joint_names`, `pinocchio_joint_names`, `sensor_of_pin`;
- `velocity_kernel`, `contact_label`, `contact_point_offsets_calf_frame_mm`;
- `sensor_timing`, `sha256` (per array).

## Conventions

- **World frame:** z up and aligned with gravity (to about 0.4°). The floor is at z = 0, with a slight slope
  (about 1°, so ground height varies by about ±2 cm over the walked area).
- **Base frame:** the URDF `trunk` link, which coincides with the IMU frame. `*_b` quantities and the IMU are in
  this frame; `*_w` quantities are in the world frame.
- **Quaternion:** w, x, y, z; rotates base-frame vectors into the world frame. Its sign is continuous, so w < 0 in
  part of the recording.
- **Legs and joints:** FR, FL, RR, RL (front right, front left, rear right, rear left). Each leg has hip
  (abduction, about x), thigh and calf (both about y). This is the Unitree SDK order. The URDF joint names are
  `FR_hip_joint`, ...
- **Units:** SI throughout (m, s, rad, N·m).

### Using the URDF with pinocchio

Pinocchio orders the joints alphabetically (FL, FR, RL, RR), so select the columns by name:

```python
import numpy as np, pinocchio as pin

model = pin.buildModelFromUrdf("data_use/robot/b1.urdf", pin.JointModelFreeFlyer())
names = list(root.attrs["joint_names"])                       # FR_hip_joint, ...
cols = [names.index(n) for n in model.names[2:]]              # skip universe, root_joint
k = 20000
w, x, y, z = state["base_quat_wxyz"][k]
q = np.concatenate([state["base_pos_w"][k], [x, y, z, w], sensor["joint_pos"][k, cols]])
data = model.createData()
pin.framesForwardKinematics(model, data, q)
fr_foot = data.oMf[model.getFrameId("FR_foot")].translation   # == state["foot_pos_w"][k, 0:3]
```

The URDF references Unitree's `.dae` meshes, which are not included. They are only needed for visualisation, not
for kinematics or dynamics.

### Using the MuJoCo model

`robot/mjcf/scene.xml` is the robot on a flat floor at z = 0. Its `qpos` has the same layout as this data:
position, quaternion w x y z, then the joints in FR, FL, RR, RL order.

```python
import mujoco

m = mujoco.MjModel.from_xml_path("data_use/robot/mjcf/scene.xml")
d = mujoco.MjData(m)
d.qpos[:] = np.concatenate([state["base_pos_w"][k], state["base_quat_wxyz"][k], sensor["joint_pos"][k]])
mujoco.mj_kinematics(m, d)
fr_foot = d.site("FR_foot").xpos                              # == state["foot_pos_w"][k, 0:3]
```

The MuJoCo model contains:

- official masses and inertias, and primitive collision shapes;
- 12 torque motors (`FR_hip`, ...);
- IMU and joint sensors;
- a `stand` keyframe.

Armature, joint damping and friction loss are not set, because Unitree publishes no values for the B1.

## How the ground truth was made

- **Base pose.** It comes from motion capture of a marker body on the torso. That body was calibrated to the URDF
  trunk frame using the foot markers and the joint encoders, which are treated as exact.
  - Marker glitches and dropouts were replaced by interpolation between good samples.
  - The pose is not otherwise smoothed. Its remaining noise is about 0.1° (0.4° at p95 while trotting) and 0.4 mm.
  - It is resampled onto the clock of the onboard data.
- **Velocities.** All velocities are zero-lag local cubic fits over 21 steps (−3 dB at 12 Hz). The kernel is in the
  root attrs (`velocity_kernel`); convolve an estimate with it to compare in the same band. At rest the velocity
  noise is a few mm/s and about 0.01–0.05 rad/s.
- **`foot_pos_w`.** Forward kinematics of the base pose and `joint_pos` through the URDF. It is exactly consistent
  with the URDF and the encoders.
- **`foot_contact_pos_w`.** `foot_pos_w` plus a constant per-foot offset in the calf frame
  (`contact_point_offsets_calf_frame_mm`). The offsets were fitted so that planted feet stay put and all four feet
  stand on the same floor.
  - The offset includes the rolling of the round foot and the difference between the real feet and the URDF; the
    real rear feet touch down about 1.1 cm higher than the URDF predicts.
  - In stance this point moves by about 4 mm rms, while the URDF foot centre moves by more and the front and rear
    feet sit about 9 mm apart in height.
  - Use `foot_contact_pos_w` when the estimator assumes a stationary contact point; use `foot_pos_w` when it uses
    the URDF foot frame.
- **`contact`.** A foot is in stance when its speed is below 0.25 m/s and it is less than 3 cm above the local
  floor. It leaves stance above 0.40 m/s or 4 cm. Stance lasts at least 15 steps and swing at least 10.
  - The foot force sensor is not used for the labels.
  - The labels agree with `foot_force >= 100` on 98.8–100% of trotting steps away from transitions.

## Timeline

| Steps | t (s) | Activity |
|---|---|---|
| 0–3480 | 0–17.4 | standing still, all feet down |
| 3481–about 35200 | 17.4–about 176 | trotting (diagonal pairs FR+RL / FL+RR), up to about 1.5 m/s, including turns |
| about 35200–40710 | about 176–203.5 | all four feet down, body posture motions: height 0.43–0.70 m, pitch and roll up to about ±15° |
| 40710–41694 | 203.5–208.5 | a short trot |
| 41695–43199 | 208.5–216.0 | standing still |

Still windows for initialisation or zero-velocity tests: about 0–3460, 35340–35460 and 41730–43199.

## Notes for estimator debugging

- **Sensor timing.**
  - The gyro (and presumably the accelerometer) lags the joint encoders and the ground truth by about 0.47 steps
    (2.3 ms).
  - `joint_vel` lags `joint_pos` by about 2–3 steps (12–15 ms); it is smoother than a finite difference of
    `joint_pos`.
  - The sensor data is left as recorded.
- **Repeated sensor samples.** A few hundred steps repeat the previous onboard sample exactly (IMU, joints and
  torque together). Treat an exact repeat as "no new measurement" if that matters.
- **IMU.**
  - At rest the accelerometer norm is 9.676 m/s² (about 1.4% below g), a sensor calibration property.
  - The gyro noise is about 0.01 rad/s per axis.
  - The accelerometer noise is about 0.04 / 0.05 / 0.09 m/s² (x / y / z).
- **Foot force.** The units are undocumented. The four-foot sum at rest is close to the robot's weight in newtons,
  but there are posture-dependent offsets. Readings drop during posture motions while the feet stay planted.
- **Mass.** Joint torques at rest imply a supported mass of about 69–71 kg; the URDF says 62.58 kg. The robot
  probably carried extra equipment. Add a trunk payload if a dynamics-based estimator needs it.
- **Ground truth accuracy.**
  - The base pitch is known to about ±0.5° in absolute terms.
  - Base position noise is under a millimetre.
  - Floor height varies by about ±2 cm across the area, because of the slope.
