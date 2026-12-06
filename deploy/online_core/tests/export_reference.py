#!/usr/bin/env python3
"""
Exports Python OnlineEstimator reference traces (kinematics, torque contact frontend, and all four
estimators: hartley_inmhe, bloesch_mhe, hartley_inekf, bloesch_ekf) into a compact IEEE-754 binary
file for C++ differential regression testing (test_online_core --trace <file>).

NOTE: Write traces to /tmp or a scratch folder — never commit dataset traces into the repository.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

from legged_estimation.data.dataset import load_estimation
from legged_estimation.models.sensors import kinematic_covariance
from legged_estimation.online import OnlineEstimator, Reading
from legged_estimation.pipeline import load_recording

MAGIC = b"LEGTRC01"
ESTIMATORS: tuple[tuple[str, str | None], ...] = (
    ("hartley_inmhe", "gn"),
    ("bloesch_mhe", "gn"),
    ("hartley_inekf", "none"),
    ("bloesch_ekf", "none"),
)


def write_string(f, s: str) -> None:
    b = s.encode("utf-8")
    f.write(struct.pack("<I", len(b)))
    f.write(b)


def write_array(f, a: np.ndarray, dtype: np.dtype) -> None:
    arr = np.ascontiguousarray(a, dtype=dtype)
    f.write(arr.tobytes())


def export_dataset(dataset: str, out_path: Path, post_still_steps: int) -> None:
    rec = load_recording(dataset)
    spec = rec.spec
    log = rec.sensors
    dt = spec.dt_s
    s0 = int(round(spec.still_window_s[0] / dt))
    still_steps = int(round(spec.startup_still_s / dt))
    total_steps = min(log.steps - s0, still_steps + post_still_steps)
    if total_steps <= still_steps:
        raise RuntimeError(f"{dataset}: not enough samples after still window ({total_steps} <= {still_steps})")

    n = log.robot.n_joints
    m = log.robot.m
    q = np.ascontiguousarray(log.q_joint[s0 : s0 + total_steps], dtype=np.float64)
    qd = np.ascontiguousarray(log.qd_joint[s0 : s0 + total_steps], dtype=np.float64)
    tau = np.ascontiguousarray(log.tau_joint[s0 : s0 + total_steps], dtype=np.float64)
    acc = np.ascontiguousarray(log.acc[s0 : s0 + total_steps], dtype=np.float64)
    gyro = np.ascontiguousarray(log.gyro[s0 : s0 + total_steps], dtype=np.float64)
    t = np.arange(total_steps, dtype=np.float64) * dt

    overrides = {"imu": {"mounting_rpy_rad": list(spec.imu.mounting_rpy_rad)}}

    # Run all four estimators through OnlineEstimator on the exact same live readings.
    est_results = {}
    kin_y = None
    kin_J = None
    kin_Ry = None
    fe_tau_ext = None
    fe_normal = None
    fe_contact = None
    accel_scale = 1.0
    still_load_n = 0.0

    for est_name, solver_name in ESTIMATORS:
        oe = OnlineEstimator(spec.robot, estimator=est_name, solver=solver_name, noise="calibrated", overrides=overrides)
        out_p = np.zeros((total_steps - still_steps, 3), dtype=np.float64)
        out_v = np.zeros((total_steps - still_steps, 3), dtype=np.float64)
        out_R = np.zeros((total_steps - still_steps, 3, 3), dtype=np.float64)
        out_bw = np.zeros((total_steps - still_steps, 3), dtype=np.float64)
        out_ba = np.zeros((total_steps - still_steps, 3), dtype=np.float64)
        capture_fe = kin_y is None
        if capture_fe:
            kin_y = np.zeros((total_steps - still_steps, m, 3), dtype=np.float64)
            kin_J = np.zeros((total_steps - still_steps, m, 3, n), dtype=np.float64)
            kin_Ry = np.zeros((total_steps - still_steps, 3 * m, 3 * m), dtype=np.float64)
            fe_tau_ext = np.zeros((total_steps - still_steps, n), dtype=np.float64)
            fe_normal = np.zeros((total_steps - still_steps, m), dtype=np.float64)
            fe_contact = np.zeros((total_steps - still_steps, m), dtype=np.uint8)
            hartley_vals = load_estimation(spec.robot, "hartley", "calibrated")

        idx = 0
        for k in range(total_steps):
            est = oe.step(Reading(t=float(t[k]), q=q[k], qd=qd[k], tau=tau[k], acc=acc[k], gyro=gyro[k], cycle=k))
            if est is None:
                continue
            out_p[idx] = est.x.p
            out_v[idx] = est.x.v
            out_R[idx] = est.x.R_WB
            out_bw[idx] = est.x.b_w
            out_ba[idx] = est.x.b_a
            if capture_fe:
                kin_y[idx] = est.inputs.sample.y
                kin_J[idx] = est.inputs.sample.J
                kin_Ry[idx] = kinematic_covariance(est.inputs.sample.J, hartley_vals.kinematics)
                fe_tau_ext[idx] = oe.front.core.last.tau_ext
                fe_normal[idx] = oe.front.core.last.normal_n
                fe_contact[idx] = est.contact.astype(np.uint8)
                accel_scale = float(oe.scale)
                if spec.frontend.load_shares is not None:
                    still_load_n = float(oe.frontend.enter_n / spec.frontend.load_shares[0])
            idx += 1

        assert idx == total_steps - still_steps
        est_results[est_name] = (out_p, out_v, out_R, out_bw, out_ba)
        print(f"  [{dataset}] {est_name}: {idx} post-still steps exported (final p = {out_p[-1]})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(MAGIC)
        write_string(f, dataset)
        write_string(f, spec.robot)
        f.write(struct.pack("<iiii", total_steps, still_steps, n, m))
        f.write(struct.pack("<dddd", dt, spec.startup_still_s, accel_scale, still_load_n))
        f.write(struct.pack("<ddd", *spec.imu.mounting_rpy_rad))
        # Raw sensor streams
        write_array(f, t, np.float64)
        write_array(f, q, np.float64)
        write_array(f, qd, np.float64)
        write_array(f, tau, np.float64)
        write_array(f, acc, np.float64)
        write_array(f, gyro, np.float64)
        # Kinematics & frontend reference on post-still steps (Hartley calibrated kinematic noise)
        write_array(f, kin_y, np.float64)
        write_array(f, kin_J, np.float64)
        write_array(f, kin_Ry, np.float64)
        write_array(f, fe_tau_ext, np.float64)
        write_array(f, fe_normal, np.float64)
        write_array(f, fe_contact, np.uint8)
        # Estimator trajectories
        f.write(struct.pack("<I", len(ESTIMATORS)))
        for est_name, _ in ESTIMATORS:
            write_string(f, est_name)
            p_arr, v_arr, R_arr, bw_arr, ba_arr = est_results[est_name]
            write_array(f, p_arr, np.float64)
            write_array(f, v_arr, np.float64)
            write_array(f, R_arr, np.float64)
            write_array(f, bw_arr, np.float64)
            write_array(f, ba_arr, np.float64)
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Python OnlineEstimator reference traces for C++ tests.")
    parser.add_argument("--dataset", required=True, help="Dataset name under datasets/ (e.g. b1, g1_arma10_take2)")
    parser.add_argument("--out", required=True, type=Path, help="Output .bin trace file path")
    parser.add_argument("--steps", type=int, default=600, help="Post-still steps to export (default: 600)")
    args = parser.parse_args()
    export_dataset(args.dataset, args.out, args.steps)


if __name__ == "__main__":
    main()
