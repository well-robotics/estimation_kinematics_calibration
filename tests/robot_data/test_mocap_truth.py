r"""
The motion capture's truth (scripts/mocap_truth.py): Motive's Y-up axes turned to Z-up by a rotation, the local cubic
fits exact on cubics, the body's rate from its orientations, B1's contact rule; on a synthetic take of a body turning
and moving with a known IMU mounting, lever and clock offset, the offset, the rotation, the lever and the bias
recovered; a take's still window and its skill's start found by their rules; on every take that keeps a truth (marker
g1) its store's truth read by the adapter, with its calibration's account.
"""

from __future__ import annotations

import json

import mocap_truth as mt
import numpy as np
import pinocchio as pin
import pytest
from scipy.spatial.transform import Rotation

from legged_estimation.data.dataset import is_lfs_pointer
from legged_estimation.paths import DATASETS

DT = 2e-3


def test_motives_axes_turn_to_z_up_by_a_rotation():
    C = mt.Y_UP_TO_Z_UP
    assert np.array_equal(C @ C.T, np.eye(3)) and np.linalg.det(C) == 1.0
    assert np.array_equal(C @ [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])  # Motive's up is z


def test_the_local_fit_is_exact_on_a_cubic_inside_and_at_the_ends():
    t = np.arange(400) * DT
    x = np.stack([1 + 2 * t - 3 * t ** 2 + 0.5 * t ** 3, np.zeros_like(t)], axis=1)
    assert np.abs(mt.local_derivative(x, DT)[:, 0] - (2 - 6 * t + 1.5 * t ** 2)).max() < 1e-8
    k = mt.kernel(DT)
    assert len(k) == 2 * mt.HALF + 1 and abs(np.dot(k, np.arange(-mt.HALF, mt.HALF + 1) * DT) - 1.0) < 1e-12


def test_the_body_rate_from_orientations_is_the_rate_they_turn_at():
    w = np.array([0.3, -1.2, 2.0])
    R = np.array([pin.exp3(w * k * DT) for k in range(200)])
    assert np.abs(mt.body_rate_on_grid(R, DT) - w).max() < 1e-9


def test_contact_follows_b1s_rule():
    """
    Enters below 0.25 m/s and 3 cm, leaves above 0.40 m/s or 4 cm; a swing shorter than 50 ms is filled and a stance
    shorter than 75 ms removed.
    """
    n = 400
    height, speed = np.zeros((n, 1)), np.zeros((n, 1))
    height[100:200], speed[100:200] = 0.10, 1.0       # 200 ms of swing
    height[150:160], speed[150:160] = 0.0, 0.0        # 20 ms slow and low within it: a stance too short
    height[300:310], speed[300:310] = 0.05, 0.5       # 20 ms up within stance: a swing too short
    contact = mt.contact_labels(height, speed, DT)[:, 0]
    assert contact[:100].all() and not contact[100:200].any() and contact[200:].all()
    height[100:200, 0], speed[100:200, 0] = 0.035, 0.3  # between the rule's two thresholds: stance holds
    assert mt.contact_labels(height, speed, DT)[:, 0].all()


def _synthetic(rng: np.random.Generator) -> tuple[dict, dict, np.ndarray, np.ndarray, float]:
    """
    A marker body still for 3 s, then turning and moving; an IMU on it with a known mounting and lever, sampled at
    500 Hz on a clock 0.37 s from the take's, each cycle stamped late in its slot.
    """
    R_mb = Rotation.from_rotvec([0.4, -0.9, 1.3]).as_matrix()
    t_mb = np.array([0.012, -0.021, 0.043])
    offset = 0.37
    start = 1_761_000_000.0

    def phi(t: np.ndarray) -> np.ndarray:
        s = np.clip(t - 3.0, 0.0, None)
        ramp = (1 - np.exp(-s)) ** 3
        return ramp[:, None] * np.stack([0.4 * np.sin(1.1 * s), 0.3 * np.sin(1.7 * s + 0.5),
                                         1.5 * np.sin(0.8 * s)], axis=1)

    def p_m(t: np.ndarray) -> np.ndarray:
        s = np.clip(t - 3.0, 0.0, None)
        ramp = (1 - np.exp(-s)) ** 3
        return np.stack([0.3 * ramp * np.sin(1.3 * s), 0.2 * ramp * np.sin(0.9 * s),
                         0.7 + 0.05 * ramp * np.sin(2.1 * s)], axis=1)

    def R_m(t: np.ndarray) -> np.ndarray:
        return np.array([pin.exp3(v) for v in phi(t)])

    frames = np.arange(0.0, 9.0, 1 / 120)
    take = {"start": start, "info": {}, "rigid_body": "synthetic", "rate_hz": 120.0, "frames": len(frames),
            "missing": 0, "t": frames, "name": "synthetic", "member": "synthetic.csv",
            "quat_xyzw": Rotation.from_matrix(np.einsum("ij,kjl->kil", mt.Y_UP_TO_Z_UP.T, R_m(frames))).as_quat(),
            "position_m": p_m(frames) @ mt.Y_UP_TO_Z_UP}
    slots = np.arange(int(8.9 / DT))
    t_cycle = slots * DT + rng.uniform(0.0, 4e-4, len(slots))  # on the take's clock
    h = 1e-4
    R0, Rp, Rq = R_m(t_cycle), R_m(t_cycle + h), R_m(t_cycle - h)
    w_m = np.array([pin.log3(a.T @ b) for a, b in zip(Rq, Rp)]) / (2 * h)
    imu = lambda t: p_m(t) + np.einsum("kij,j->ki", R_m(t), t_mb)  # noqa: E731
    pdd = (imu(t_cycle + h) - 2 * imu(t_cycle) + imu(t_cycle - h)) / h ** 2
    R_wb = R0 @ R_mb
    sensors = {"stamp_ns": np.round((start + offset + t_cycle) * 1e9).astype(np.int64),
               "imu_gyro": w_m @ R_mb, "imu_acc": np.einsum("kji,kj->ki", R_wb, pdd + [0.0, 0.0, mt.GRAVITY]),
               "joint_pos": np.zeros((len(slots), 1))}
    return take, sensors, R_mb, t_mb, offset


def test_a_synthetic_takes_offset_mounting_and_lever_are_recovered(rng):
    take, sensors, R_mb, t_mb, offset = _synthetic(rng)
    take["offset"], take["correlation"] = mt.align(take, mt.grid_signal(sensors, take, DT, margin_s=1.0))
    assert abs(take["offset"] - offset) < 4e-4 and take["correlation"] > 0.999  # the stamps' lateness, up to 0.4 ms
    mt.cut(take, sensors, DT, [0])
    scale = mt.accel_scale([take])
    assert abs(scale - 1.0) < 1e-9  # at rest the synthetic accelerometer reads g
    calibration = mt.calibrate([take], scale)
    turn = np.degrees(np.linalg.norm(Rotation.from_matrix(calibration["R_mb"].T @ R_mb).as_rotvec()))
    assert turn < 0.05, turn
    assert np.abs(calibration["t_mb"] - t_mb).max() < 2e-3, calibration["t_mb"]
    assert np.abs(calibration["accel_bias"]).max() < 0.05


def test_the_still_window_is_the_first_still_run_and_the_skill_starts_before_the_motion():
    """
    Bins of 0.1 s still where the gyro and the truth's speed stay low: the first run from 0.5 s of at least 0.5 s, the
    whole run, past a bin that moves too soon; a run too short is not one; the skill 0.5 s before the first fast turn,
    not before the still window's end.
    """
    n = int(round(10.0 / DT))
    gyro, v = np.full((n, 3), 0.005), np.zeros((n, 3))
    gyro[int(0.7 / DT):int(0.9 / DT)] = 0.2  # moves from 0.7 to 0.9 s: the run from 0.5 s is too short
    v[int(3.4 / DT):, 0] = 0.06  # moves from 3.4 s: still from 0.9 to 3.4 s
    w_b = np.zeros((n, 3))
    w_b[int(5.0 / DT):, 2] = 0.5
    truth = {"v_w": v, "w_b": w_b}
    assert mt.measured_still(truth, {"gyro_grid": gyro}, DT) == (0.9, 3.4)
    v[int(3.4 / DT):, 0] = 0.12  # faster than the skill's 0.1 m/s from 3.4 s
    assert mt.skill_start(truth, DT, 3.4) == 3.4  # 0.5 s before 3.4 s, but not before the window's end
    assert mt.skill_start({"v_w": np.zeros((n, 3)), "w_b": w_b}, DT, 3.4) == 4.5
    assert mt.skill_start({"v_w": np.zeros((n, 3)), "w_b": np.zeros((n, 3))}, DT, 3.4) is None
    gyro[int(1.2 / DT):int(1.3 / DT)] = 0.2
    v[:] = 0.0
    v[int(1.6 / DT):, 0] = 0.06
    assert mt.measured_still(truth, {"gyro_grid": gyro}, DT) is None  # 0.3 s runs only


def _takes() -> list[str]:
    return sorted(d.name for d in DATASETS.glob("g1_*_take*")
                  if (d / "dataset.yaml").exists() and (d / f"{d.name}.zarr" / "data" / "state").exists())


@pytest.mark.g1
@pytest.mark.parametrize("name", _takes())
def test_each_takes_truth_is_read_with_its_calibrations_account(name):
    """
    The adapter reads the store's truth on its own grid, every field; the store records one calibration for each bag's
    takes, each take's offset within a few milliseconds of the others' (at most 10.8 ms on the 42 takes) and its own
    lever and rotation near the joint fit (at most 1.8 cm and 0.97 deg), and a truth whose planted feet stay near put:
    at the toe, the descriptions' contact point, which rolls in stance, their median speed is 0.2 to 5.8 cm/s (below the
    ankle on the arma0 takes it was under 1). The bounds catch a broken calibration, not the contact point's choice.
    """
    store = DATASETS / name / f"{name}.zarr"
    if is_lfs_pointer(store / ".zattrs"):
        pytest.skip(f"datasets/{name} holds no data here (git lfs pull)")
    from legged_estimation.pipeline import load_recording

    recording = load_recording(name)
    truth, log = recording.truth, recording.sensors
    assert truth is not None and truth.p.shape == (log.steps, 3) and truth.R_WB.shape == (log.steps, 3, 3)
    assert truth.contact.shape == (log.steps, 2) and len(truth.velocity_kernel) == 2 * mt.HALF + 1
    assert np.all(np.isfinite(truth.v_b)) and np.all(np.isfinite(truth.w_b))
    attrs = json.loads((store / ".zattrs").read_text())
    calibration, take = attrs["calibration"], attrs["take"]
    offsets = [v["offset_s"] for v in calibration["per_take"].values()]
    assert max(offsets) - min(offsets) < 0.02 and take["correlation"] > mt.ALIGNED
    own = calibration["per_take"][name]
    assert np.abs(np.array(own["lever_alone_m"]) - calibration["t_mb_m"]).max() < 0.025
    assert np.linalg.norm(np.array(own["rotation_alone_rotvec_deg"]) - calibration["R_mb_rotvec_deg"]) < 1.5
    assert take["checks"]["stance_speed_median_mps"] < 0.08
