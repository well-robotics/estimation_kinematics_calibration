r"""
The audit of a new G1 log, written with its provenance to results/g1/<commit12>/<UTC>-audit-<dataset>/audit.json:

    python scripts/g1_check.py audit <dataset>        timing, repeats, still windows, the IMU's mounting and lag

The audit reads the store beside the recording: the cycles' stamps, and the IMU's own orientation estimate, which no
estimator reads. The IMU's mounting is the angle between its specific force at rest and the normal of both soles,
from the kinematics with both feet flat on a level floor. Its lag is the shift that best fits the gyro to the rate
the kinematics gives for the pelvis, -J_w(q) dq of the foot in single stance, over the samples where that foot is level
within --level-deg by the IMU's orientation estimate (not rolling on its heel or toe), with the rotation between the
two rates fitted at each shift (Kabsch); a fractional shift interpolates the kinematics linearly.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

import numpy as np
import pinocchio as pin
import zarr

from legged_estimation import provenance
from legged_estimation.data import rosbag
from legged_estimation.data.log import Recording, stale_mask
from legged_estimation.data.preprocessing import still_window
from legged_estimation.models.sensors import GRAVITY_NORM
from legged_estimation.paths import DATASETS
from legged_estimation.pipeline import load_recording

CHECKS = ("audit",)


def store_of(recording: Recording) -> zarr.Group:
    return zarr.open_group(str(recording.spec.directory / recording.spec.store), mode="r")


def on_grid(recording: Recording, array: np.ndarray) -> np.ndarray:
    """
    A per-cycle array of the store placed on the recording's grid, as the adapter places the sensors.
    """
    stamps = np.asarray(store_of(recording)["data/sensor/stamp_ns"][:])
    k, _ = rosbag.grid_indices(stamps, recording.sensors.dt)
    return np.asarray(array)[rosbag.cycle_of_grid(k)]


def timing(recording: Recording) -> dict:
    stamps = np.asarray(store_of(recording)["data/sensor/stamp_ns"][:])
    dt = recording.sensors.dt
    k, moved = rosbag.grid_indices(stamps, dt)
    steps = np.diff(k)
    late = (stamps - stamps[0]) * 1e-9 / dt - k
    gaps = {int(n): int(c) for n, c in zip(*np.unique(steps[steps > 1], return_counts=True))}
    return {"cycles": int(len(stamps)), "grid": int(k[-1] + 1), "dropped": int(k[-1] + 1 - len(stamps)),
            "moved": int(moved), "gaps_by_slots": gaps, "longest_gap_s": float(steps.max() * dt),
            "duration_s": float(k[-1] * dt),
            "lateness_in_slot_percentiles": dict(zip(("0", "1", "50", "99", "100"),
                                                     np.percentile(late - late.min(), [0, 1, 50, 99, 100]).round(3)
                                                     .tolist()))}


def repeats(recording: Recording) -> dict:
    """
    Samples that repeat the previous one exactly, the dropped cycles the adapter fills among them.
    """
    log = recording.sensors
    dropped = np.zeros(log.steps, dtype=bool)
    dropped[1:] = np.diff(on_grid(recording, np.arange(store_of(recording)["data/sensor/stamp_ns"].shape[0]))) == 0
    joints = stale_mask(log.q_joint)
    imu = stale_mask(np.concatenate([log.acc, log.gyro], axis=1))
    return {"joint_rows": int(joints.sum()), "imu_rows": int(imu.sum()), "dropped_cycles": int(dropped.sum()),
            "joint_rows_of_the_robot": int((joints & ~dropped).sum()),
            "imu_rows_of_the_robot": int((imu & ~dropped).sum())}


def still_candidates(recording: Recording, gyro_max: float = 0.02, joint_rate_max: float = 0.06, bin_s: float = 0.5,
                     minimum_s: float = 3.0) -> list[list[float]]:
    """
    Stretches of at least minimum_s made of bin_s bins whose gyro and fastest joint stay under the limits at their 95th
    percentiles: candidates for the still window, a standing robot under its controller swaying a little.
    """
    log = recording.sensors
    width = int(round(bin_s / log.dt))
    bins = log.steps // width
    gyro = np.linalg.norm(log.gyro[:bins * width], axis=1).reshape(bins, width)
    joints = np.abs(log.qd_joint[:bins * width]).max(axis=1).reshape(bins, width)
    quiet = (np.percentile(gyro, 95, axis=1) < gyro_max) & (np.percentile(joints, 95, axis=1) < joint_rate_max)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], quiet.astype(int), [0]])))
    return [[round(a * width * log.dt, 3), round(b * width * log.dt, 3)] for a, b in zip(edges[::2], edges[1::2])
            if (b - a) * width * log.dt >= minimum_s]


def _model(recording: Recording) -> tuple[pin.Model, pin.Data, list[int], int, np.ndarray]:
    robot = recording.sensors.robot
    model = pin.buildModelFromUrdf(str(robot.urdf))
    order = [model.getJointId(name) - 1 for name in robot.joint_names]
    q_index = np.empty(len(order), dtype=int)
    q_index[order] = np.arange(len(order))
    feet = [model.getFrameId(c.frame) for c in robot.contacts]
    return model, model.createData(), feet, model.getFrameId(robot.imu_frame), q_index


def _pin_order(q_sensor: np.ndarray, q_index: np.ndarray) -> np.ndarray:
    return q_sensor[..., q_index]


def mounting(recording: Recording) -> dict:
    """
    The IMU's tilt from the soles' normal over the log's whole still window, both feet flat on a level floor, in the
    URDF's IMU frame: the unit's mounting (robot.yaml imu.mounting_rpy_rad, a dataset's override).
    """
    log, spec = recording.sensors, recording.spec
    window = still_window(log, replace(spec, startup_still_s=spec.still_window_s[1] - spec.still_window_s[0]))
    model, data, feet, imu, q_index = _model(recording)
    normals = []
    for k in range(window.start, window.end, 25):
        pin.framesForwardKinematics(model, data, _pin_order(log.q_joint[k], q_index))
        R_wi = data.oMf[imu].rotation
        normals += [R_wi.T @ data.oMf[f].rotation[:, 2] for f in feet]
    n = np.mean(normals, axis=0)
    n /= np.linalg.norm(n)
    up = window.up_b / np.linalg.norm(window.up_b)
    axis = np.cross(n, up)
    angle = float(np.degrees(np.arctan2(np.linalg.norm(axis), np.dot(n, up))))
    spread = float(np.degrees(np.max([np.arccos(np.clip(np.dot(v / np.linalg.norm(v), n), -1.0, 1.0))
                                      for v in normals])))
    return {"window_s": list(spec.still_window_s), "accel_scale": window.accel_scale,
            "specific_force_norm": float(GRAVITY_NORM / window.accel_scale),
            "gyro_mean_radps": window.gyro_mean.tolist(),
            "soles_normal_in_b": n.round(6).tolist(), "specific_force_direction_in_b": up.round(6).tolist(),
            "tilt_deg": angle, "tilt_about_b_x_deg": float(np.degrees(np.arctan2(up[1], up[2]) -
                                                                      np.arctan2(n[1], n[2]))),
            "tilt_about_b_y_deg": float(np.degrees(np.arctan2(-up[0], up[2]) - np.arctan2(-n[0], n[2]))),
            "soles_spread_deg": spread}


def _kabsch(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    The rotation R minimizing sum |target - R source|^2.
    """
    u, _, vt = np.linalg.svd(source.T @ target)
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    return vt.T @ d @ u.T


def lag(recording: Recording, level_deg: float, stance_n: float, swing_n: float, span: float, step: float) -> dict:
    """
    The IMU's lag behind the joints from single-stance samples with the stance foot level (the module's docstring).
    """
    log = recording.sensors
    if log.contact_signal is None:
        raise SystemExit(f"{recording.spec.name}: no foot wrench to pick single stance from")
    quat = on_grid(recording, store_of(recording)["data/sensor/imu_quat_wxyz"][:]).astype(np.float64)
    model, data, feet, imu, q_index = _model(recording)
    a, b = recording.spec.evaluation.timeline_s[recording.spec.evaluation.results_segment]
    first, last = int(round(a / log.dt)), int(round(b / log.dt))
    rate = np.zeros((log.steps, len(feet), 3))
    level = np.full((log.steps, len(feet)), 90.0)
    for k in range(first, last):
        q = _pin_order(log.q_joint[k], q_index)
        v = _pin_order(log.qd_joint[k], q_index)
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacements(model, data)
        R_wi = data.oMf[imu].rotation
        w, x, y, z = quat[k]
        R_imu = pin.Quaternion(w, x, y, z).toRotationMatrix()
        for i, f in enumerate(feet):
            J = pin.getFrameJacobian(model, data, f, pin.LOCAL_WORLD_ALIGNED)
            rate[k, i] = R_wi.T @ (J[3:] @ v)
            sole = R_imu @ R_wi.T @ data.oMf[f].rotation[:, 2]
            level[k, i] = np.degrees(np.arccos(np.clip(sole[2], -1.0, 1.0)))
    out = {}
    m = len(log.robot.contact_names)
    for i, contact in enumerate(log.robot.contact_names):
        others = [j for j in range(m) if j != i]
        mask = np.zeros(log.steps, dtype=bool)
        swing_ok = np.all(log.contact_signal[first:last, others] < swing_n, axis=1) if others else True
        mask[first:last] = (log.contact_signal[first:last, i] > stance_n) & swing_ok
        mask &= level[:, i] < level_deg
        mask &= np.linalg.norm(log.gyro, axis=1) > 0.1
        shifts, residuals = [], []
        for shift in np.arange(-span, span + step / 2, step):
            src = np.arange(log.steps) - shift
            ok = mask & (src >= first) & (src <= last - 2)
            i0 = np.floor(src[ok]).astype(int)
            frac = (src[ok] - i0)[:, None]
            i1 = i0 + 1
            kin = -((1 - frac) * rate[i0, i] + frac * rate[i1, i])
            R = _kabsch(kin, log.gyro[ok])
            residuals.append(float(np.sqrt(np.mean(np.sum((log.gyro[ok] - kin @ R.T) ** 2, axis=1)))))
            shifts.append(round(float(shift), 3))
        best = int(np.argmin(residuals))
        zero = int(np.argmin(np.abs(shifts)))
        src = np.arange(log.steps) - shifts[best]
        ok = mask & (src >= first) & (src <= last - 2)
        i0 = np.floor(src[ok]).astype(int)
        frac = (src[ok] - i0)[:, None]
        kin = -((1 - frac) * rate[i0, i] + frac * rate[i0 + 1, i])
        R = _kabsch(kin, log.gyro[ok])
        gyro_rms = float(np.sqrt(np.mean(np.sum(log.gyro[mask] ** 2, axis=1))))
        out[contact] = {"samples": int(mask.sum()), "segment_s": [a, b], "gyro_rms_radps": gyro_rms,
                        "best_shift_samples": shifts[best], "residual_rms_radps": residuals[best],
                        "residual_at_0": residuals[zero] if abs(shifts[zero]) < 1e-9 else None,
                        "rotation_vector_deg": np.degrees(pin.log3(R)).round(3).tolist(),
                        "residuals": dict(zip(map(str, shifts), np.round(residuals, 5).tolist()))}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("check", choices=CHECKS)
    parser.add_argument("target", help="the dataset")
    parser.add_argument("--level-deg", type=float, default=2.0, help="a stance foot's largest tilt, by the IMU's own "
                        "orientation estimate, for the lag's samples")
    parser.add_argument("--stance-n", type=float, default=250.0, help="the stance foot's least onboard normal force")
    parser.add_argument("--swing-n", type=float, default=30.0, help="the other foot's largest onboard normal force")
    parser.add_argument("--span", type=float, default=3.0, help="the largest shift tried, samples")
    parser.add_argument("--step", type=float, default=0.1, help="the shifts' spacing, samples")
    args = parser.parse_args()
    if not (DATASETS / args.target / "dataset.yaml").exists():
        raise SystemExit(f"no dataset {args.target}")
    recording = load_recording(args.target)
    record = provenance.start("g1", f"audit-{args.target}", config=vars(args), argv=sys.argv,
                              dataset=args.target, robot=recording.spec.robot)
    out = {"timing": timing(recording), "repeats": repeats(recording),
           "still_candidates_s": still_candidates(recording), "mounting": mounting(recording),
           "lag": lag(recording, args.level_deg, args.stance_n, args.swing_n, args.span, args.step)}
    path = provenance.write_result(provenance.finish(record),
                                   {f"{args.check}.json": json.dumps(out, indent=1).encode()})
    print(json.dumps(out, indent=1)[:6000])
    print(f"results: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
