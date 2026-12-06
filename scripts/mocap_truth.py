r"""
A truth for a G1 log from OptiTrack takes of a marker body on its pelvis (scripts/import_bag.py --takes):

    clock     a frame's stamp time = Motive's start of the take (its local time, --mocap-utc-offset-h) + its own time +
              an offset: the one that best correlates the body's rate magnitude over +-2 frames with the gyro's mean
              over the same interval (searched over +-3 s, then to 0.2 ms)
    world     Motive's Y-up axes (x forward, y up, z right) turned to Z-up, p_zup = C p_yup; z = 0 the floor under the
              feet in the take's still window
    rotation  R_mb, the IMU's axes in the marker body's, by Kabsch of the body's rate (+-2 frames) on the gyro's mean,
              every take at once
    lever     t_mb, the IMU's origin in the marker body's axes, with the accelerometer's bias b_a, by least squares on
              a = R_mb^T (R_m^T (p_m'' + g e_z) + ([alpha]x + [w]x^2) t_mb) + b_a over every take at once, w and alpha
              the gyro's in the marker body's axes, both sides averaged over 13 samples, a scaled as at rest
    pose      R_WB = R_m R_mb, p = p_m + R_m t_mb on the log's grid (cubic spline and slerp of the 120 Hz frames)
    velocity  v, w and the feet's velocity: zero-lag local cubic fits over 53 samples (0.104 s, B1's band), the first
              or last window's fit within 26 samples of an end; the kernel is the store's state attrs velocity_kernel
    feet      each contact point by the robot's kinematics from the pose; contact by B1's rule: below 0.25 m/s and
              within 3 cm of the floor enters stance, above 0.40 m/s or 4 cm leaves it, stance at least 75 ms and
              swing 50 ms

The checks it reports, the rate's residual against the gyro and the planted feet's speed and height, are the truth's
own account of itself; each take's SOURCE.md and its store's attrs record them (scripts/import_bag.py).
"""

from __future__ import annotations

import csv
import datetime
import io

import numpy as np
import pinocchio as pin
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_coeffs
from scipy.spatial.transform import Rotation, Slerp

from legged_estimation.data import rosbag

Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
HALF = 26  # samples either side of the local cubic fit: 53 in all, 0.104 s at 500 Hz
GRAVITY = 9.81
STILL_S = (0.5, 2.5)  # a take's still window before it is measured, s from its first sample: the robot stands at first
STILL_BIN_S = 0.1  # the still window is measured in bins of this length, from STILL_S[0]
# A bin is still where the gyro's norm stays below STILL_RATE at its 95th percentile (at rest 0.013 to 0.019, its noise)
# and the truth's speed below STILL_SPEED, half the skill's SKILL_SPEED: at rest the truth reads about 0.001 m/s, but a
# marker's jitter lifts a bin to 0.02 now and then while the gyro stays still (delay2's take 1, hist8's take 3).
STILL_SPEED_MPS = 0.05
STILL_RATE_RADPS = 0.03
STILL_MIN_S = 0.5  # the shortest still window, as the agile clips' own (0.26 to 0.66 s); none fails the take's check
ALIGNED = 0.99  # the clock's alignment fails below this correlation of the two rates' magnitudes
# the skill starts this long before the truth's body first turns faster than SKILL_RATE or moves faster than SKILL_SPEED
SKILL_LEAD_S, SKILL_RATE_RADPS, SKILL_SPEED_MPS = 0.5, 0.3, 0.1
ACCEL_ROWS = 30  # samples left out at either end of the accelerometer's fit, and every second one used
RATE_FRAMES = 2  # the body's rate over +-2 frames, 33 ms at 120 Hz


def read_take(text: str, utc_offset_h: float) -> dict:
    """
    A Motive 1.25 CSV export of one rigid body: its start on the epoch's clock, its frames' time, orientation and
    position, in its own Y-up axes, m.
    """
    rows = list(csv.reader(io.StringIO(text)))
    info = dict(zip(rows[0][::2], rows[0][1::2]))
    start = datetime.datetime.strptime(info["Capture Start Time"], "%Y-%m-%d %I.%M.%S.%f %p").replace(
        tzinfo=datetime.timezone(datetime.timedelta(hours=utc_offset_h))).timestamp()
    header = next(k for k, r in enumerate(rows) if r and r[0] == "Frame")
    names = rows[header - 3]
    body = [r for r in rows[header + 1:] if r and r[0]]
    values = np.array([[float(x) if x else np.nan for x in r[1:9]] for r in body])
    good = ~np.isnan(values).any(axis=1)
    return {"start": start, "info": info, "rigid_body": names[2], "rate_hz": float(info["Export Frame Rate"]),
            "frames": len(values), "missing": int((~good).sum()), "t": values[good, 0],
            "quat_xyzw": values[good, 1:5], "position_m": values[good, 5:8] / 1000.0}


def world_pose(take: dict) -> tuple[np.ndarray, np.ndarray]:
    R = Y_UP_TO_Z_UP @ Rotation.from_quat(take["quat_xyzw"]).as_matrix()
    return R, take["position_m"] @ Y_UP_TO_Z_UP.T


class GridSignal:
    """
    A per-sample signal of the grid, each sample held over the slot centred on its time t0 + k dt, and its mean over
    any interval: held from its time instead, the gyro would read half a slot late against the frames.
    """

    def __init__(self, t0: float, dt: float, x: np.ndarray):
        self.t0, self.dt, self.x = t0, dt, x
        self.cum = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0) * dt])

    def integral(self, t: np.ndarray) -> np.ndarray:
        s = (t - self.t0) / self.dt + 0.5
        i = np.clip(np.floor(s).astype(int), 0, len(self.x) - 1)
        return self.cum[i] + (s - i)[:, None] * self.x[i] * self.dt

    def mean(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (self.integral(b) - self.integral(a)) / (b - a)[:, None]

    def covers(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (a > self.t0 + 0.01) & (b < self.t0 + (len(self.x) - 1) * self.dt - 0.01)


def on_grid(sensors: dict, keep: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """
    The kept cycles on the adapter's grid (data/rosbag.py): each grid sample's cycle, and the grid's times on the
    stamps' clock, the first cycle's stamp + k dt.
    """
    stamps = sensors["stamp_ns"][keep]
    k, _ = rosbag.grid_indices(stamps, dt)
    return np.flatnonzero(keep)[rosbag.cycle_of_grid(k)], stamps[0] * 1e-9 + np.arange(k[-1] + 1) * dt


def grid_signal(sensors: dict, take: dict, dt: float, margin_s: float) -> GridSignal:
    """
    The gyro on the grid of the cycles within margin_s of the take by its clock, for its alignment.
    """
    s = sensors["stamp_ns"] * 1e-9
    keep = (s >= take["start"] + take["t"][0] - margin_s) & (s <= take["start"] + take["t"][-1] + margin_s)
    cycle, t = on_grid(sensors, keep, dt)
    return GridSignal(t[0], dt, sensors["imu_gyro"][cycle].astype(np.float64))


def body_rate(take: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The marker body's rate in its own axes over +-RATE_FRAMES frames: from, to (the take's own times) and the rate.
    """
    R, _ = world_pose(take)
    t = take["t"]
    a, b = np.arange(0, len(t) - 2 * RATE_FRAMES), np.arange(2 * RATE_FRAMES, len(t))
    w = np.array([pin.log3(R[i].T @ R[j]) for i, j in zip(a, b)]) / (t[b] - t[a])[:, None]
    return t[a], t[b], w


def align(take: dict, gyro: GridSignal, search_s: float = 3.0, step_s: float = 2e-4) -> tuple[float, float]:
    """
    The offset from the take's clock to the stamps' that best correlates the two rates' magnitudes, and the
    correlation there.
    """
    a, b, w = body_rate(take)
    magnitude = np.linalg.norm(w, axis=1)

    def score(offset: float) -> float:
        ta, tb = take["start"] + a + offset, take["start"] + b + offset
        inside = gyro.covers(ta, tb)
        return float(np.corrcoef(np.linalg.norm(gyro.mean(ta[inside], tb[inside]), axis=1), magnitude[inside])[0, 1])

    coarse = np.arange(-search_s, search_s, 1e-2)
    best = coarse[int(np.argmax([score(o) for o in coarse]))]
    fine = np.arange(best - 2e-2, best + 2e-2, step_s)
    scores = [score(o) for o in fine]
    return float(fine[int(np.argmax(scores))]), float(max(scores))


def cut(take: dict, sensors: dict, dt: float, columns: list[int]) -> None:
    """
    The cycles the aligned take covers, on their grid, with the take's pose there: every grid time within the frames'.
    """
    s = sensors["stamp_ns"] * 1e-9
    first, last = take["start"] + take["t"][0] + take["offset"], take["start"] + take["t"][-1] + take["offset"]
    keep = (s >= first) & (s <= last - 2 * dt)
    cycle, t = on_grid(sensors, keep, dt)
    R_m, p_m = world_pose(take)
    frames = take["start"] + take["t"] + take["offset"]
    take.update(interval_ns=(int(sensors["stamp_ns"][keep][0]), int(sensors["stamp_ns"][keep][-1])), t_grid=t,
                R_grid=Slerp(frames, Rotation.from_matrix(R_m))(t).as_matrix(), p_grid=CubicSpline(frames, p_m)(t),
                p_spline=CubicSpline(frames, p_m), gyro_grid=sensors["imu_gyro"][cycle].astype(np.float64),
                acc_grid=sensors["imu_acc"][cycle].astype(np.float64),
                q_grid=sensors["joint_pos"][cycle].astype(np.float64)[:, columns],
                gyro=GridSignal(t[0], dt, sensors["imu_gyro"][cycle].astype(np.float64)))


def still(take: dict, dt: float) -> slice:
    """
    The take's still window on its grid: the measured one (measured_still) once there is one, else STILL_S.
    """
    a, b = take.get("still_s") or STILL_S
    return slice(int(round(a / dt)), int(round(b / dt)))


def measured_still(truth_: dict, take: dict, dt: float) -> tuple[float, float] | None:
    """
    The take's still window from its gyro and its truth: the first run of bins of STILL_BIN_S from STILL_S[0] on whose
    gyro norm and truth speed stay below STILL_RATE_RADPS and STILL_SPEED_MPS at their 95th percentile, at least
    STILL_MIN_S long, the whole run; None when there is none.
    """
    n, first = int(round(STILL_BIN_S / dt)), int(round(STILL_S[0] / dt))
    speed = np.linalg.norm(truth_["v_w"], axis=1)
    rate = np.linalg.norm(take["gyro_grid"], axis=1)
    starts = range(first, len(speed) - n + 1, n)
    still_bins = [np.percentile(speed[k:k + n], 95) < STILL_SPEED_MPS and np.percentile(rate[k:k + n], 95)
                  < STILL_RATE_RADPS for k in starts]
    run = 0
    for i, ok in enumerate([*still_bins, False]):
        if ok:
            run += 1
            continue
        if run * n * dt >= STILL_MIN_S - 1e-9:
            return round(starts[i - run] * dt, 9), round((starts[i - run] + run * n) * dt, 9)
        run = 0
    return None


def skill_start(truth_: dict, dt: float, after_s: float) -> float | None:
    """
    When the skill starts: SKILL_LEAD_S before the truth's body first turns faster than SKILL_RATE_RADPS or moves faster
    than SKILL_SPEED_MPS, not before after_s, on a whole sample; None if it never does.
    """
    moving = np.flatnonzero((np.linalg.norm(truth_["w_b"], axis=1) > SKILL_RATE_RADPS)
                            | (np.linalg.norm(truth_["v_w"], axis=1) > SKILL_SPEED_MPS))
    if not len(moving):
        return None
    return round(max(int(moving[0]) - int(round(SKILL_LEAD_S / dt)), int(round(after_s / dt))) * dt, 9)


def accel_scale(takes: list[dict]) -> float:
    """
    g over the specific force's norm at rest, the takes' still windows together.
    """
    dt = takes[0]["t_grid"][1] - takes[0]["t_grid"][0]
    rest = np.concatenate([t["acc_grid"][still(t, dt)] for t in takes])
    return float(GRAVITY / np.linalg.norm(rest.mean(axis=0)))


def kabsch(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(source.T @ target)
    return vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def box(x: np.ndarray, n: int = 13) -> np.ndarray:
    k = np.ones(n) / n
    return np.stack([np.convolve(x[:, j], k, mode="same") for j in range(x.shape[1])], axis=1)


def calibrate(takes: list[dict], scale: float) -> dict:
    """
    R_mb and t_mb with the accelerometer's bias (the module's docstring) over every take at once, with each take's
    residuals and its lever fitted alone.
    """
    pairs = []
    for take in takes:
        a, b, w = body_rate(take)
        ta, tb = take["start"] + a + take["offset"], take["start"] + b + take["offset"]
        inside = take["gyro"].covers(ta, tb)
        pairs.append((w[inside], take["gyro"].mean(ta[inside], tb[inside])))
    R_bm = kabsch(np.concatenate([w for w, _ in pairs]), np.concatenate([g for _, g in pairs]))
    R_mb = R_bm.T
    systems = []
    for take in takes:
        t_g, R_g = take["t_grid"], take["R_grid"]
        dt = t_g[1] - t_g[0]
        w_m = box(take["gyro_grid"]) @ R_mb.T
        alpha_m = np.gradient(w_m, dt, axis=0)
        base = np.einsum("ij,kj->ki", R_mb.T, np.einsum("kji,kj->ki", R_g,
                                                         box(take["p_spline"](t_g, 2)) + np.array([0.0, 0.0, GRAVITY])))
        rows = range(ACCEL_ROWS, len(t_g) - ACCEL_ROWS, 2)
        A = np.stack([np.hstack([R_mb.T @ (skew(alpha_m[k]) + skew(w_m[k]) @ skew(w_m[k])), np.eye(3)]) for k in rows])
        b = (box(take["acc_grid"]) * scale - base)[list(rows)]
        systems.append((A.reshape(-1, 6), b.reshape(-1)))
    A = np.vstack([s[0] for s in systems])
    b = np.concatenate([s[1] for s in systems])
    solution, *_ = np.linalg.lstsq(A, b, rcond=None)
    per_take = {}
    for take, (w, g), (A_t, b_t) in zip(takes, pairs, systems):
        alone, *_ = np.linalg.lstsq(A_t, b_t, rcond=None)
        per_take[take["name"]] = {
            "offset_s": take["offset"], "correlation": take["correlation"],
            "rate_residual_rms_radps": float(np.sqrt(np.mean(np.sum((g - w @ R_bm.T) ** 2, axis=1)))),
            "rate_rms_radps": float(np.sqrt(np.mean(np.sum(g ** 2, axis=1)))),
            "rotation_alone_rotvec_deg": np.degrees(Rotation.from_matrix(kabsch(w, g).T).as_rotvec()).tolist(),
            "lever_alone_m": alone[:3].tolist(),
            "accel_residual_rms_mps2": float(np.sqrt(np.mean(np.sum((b_t - A_t @ solution).reshape(-1, 3) ** 2,
                                                                    axis=1))))}
    return {"R_mb": R_mb, "t_mb": solution[:3], "accel_bias": solution[3:], "accel_scale": scale,
            "singular_values": np.linalg.svd(A, compute_uv=False).tolist(), "per_take": per_take}


def calibration_attrs(calibration: dict) -> dict:
    return {"R_mb": calibration["R_mb"].tolist(),
            "R_mb_rotvec_deg": np.degrees(Rotation.from_matrix(calibration["R_mb"]).as_rotvec()).tolist(),
            "t_mb_m": calibration["t_mb"].tolist(), "accel_bias_mps2": calibration["accel_bias"].tolist(),
            "accel_scale": calibration["accel_scale"], "singular_values": calibration["singular_values"],
            "per_take": calibration["per_take"]}


def kernel(dt: float) -> np.ndarray:
    """
    The derivative row of a centred local cubic least-squares fit over 2 HALF + 1 samples (zero lag), for
    np.correlate.
    """
    return savgol_coeffs(2 * HALF + 1, 3, deriv=1, delta=dt, use="dot")


def local_derivative(x: np.ndarray, dt: float) -> np.ndarray:
    """
    The derivative of a local cubic fit over 2 HALF + 1 samples at every sample: centred inside, the first or last
    window's fit within HALF of either end. x has shape (T, d).
    """
    n = 2 * HALF + 1
    out = np.empty_like(x, dtype=np.float64)
    c = kernel(dt)
    for j in range(x.shape[1]):
        out[HALF:-HALF, j] = np.correlate(x[:, j], c, mode="valid")
    for edge, window in ((range(HALF), slice(0, n)), (range(len(x) - HALF, len(x)), slice(len(x) - n, len(x)))):
        t = np.arange(len(x))[window] * dt
        coef = np.polyfit(t, x[window], 3)
        for k in edge:
            out[k] = 3 * coef[0] * (k * dt) ** 2 + 2 * coef[1] * (k * dt) + coef[2]
    return out


def body_rate_on_grid(R: np.ndarray, dt: float) -> np.ndarray:
    """
    The body's rate in its own axes from its orientations: a local cubic fit of log(R_k^T R_j) over the window.
    """
    n = 2 * HALF + 1
    out = np.empty((len(R), 3))
    for k in range(len(R)):
        lo = min(max(k - HALF, 0), len(R) - n)
        j = np.arange(lo, lo + n)
        phi = np.array([pin.log3(R[k].T @ R[i]) for i in j])
        out[k] = np.polyfit((j - k) * dt, phi, 3)[2]
    return out


def contact_labels(height: np.ndarray, speed: np.ndarray, dt: float) -> np.ndarray:
    """
    B1's rule (the module's docstring), per foot: the hysteresis, then swings shorter than 50 ms filled, then
    stances shorter than 75 ms removed.
    """
    stance_min, swing_min = int(round(0.075 / dt)), int(round(0.050 / dt))
    out = np.zeros(height.shape, dtype=bool)
    for f in range(height.shape[1]):
        state = False
        for k in range(len(height)):
            if not state and speed[k, f] < 0.25 and height[k, f] < 0.03:
                state = True
            elif state and (speed[k, f] > 0.40 or height[k, f] > 0.04):
                state = False
            out[k, f] = state
        for value, shortest in ((False, swing_min), (True, stance_min)):
            x = out[:, f]
            edges = np.flatnonzero(np.diff(np.concatenate([[not x[0]], x, [not x[-1]]])))
            for a, b in zip(edges[:-1], edges[1:]):
                if x[a] == value and b - a < shortest and a > 0 and b < len(x):
                    x[a:b] = not value
            out[:, f] = x
    return out


def truth(take: dict, calibration: dict, kinematics: object, dt: float) -> dict:
    """
    The take's truth on its grid (the module's docstring) and its checks.
    """
    R = take["R_grid"] @ calibration["R_mb"]
    p = take["p_grid"] + np.einsum("kij,j->ki", take["R_grid"], calibration["t_mb"])
    y, _ = kinematics.contacts_log(take["q_grid"])
    feet = p[:, None, :] + np.einsum("kij,kfj->kfi", R, y)
    floor = float(np.median(feet[still(take, dt), :, 2]))
    p = p - [0.0, 0.0, floor]
    feet = feet - [0.0, 0.0, floor]
    v_w = local_derivative(p, dt)
    w_b = body_rate_on_grid(R, dt)
    feet_v = np.stack([local_derivative(feet[:, f], dt) for f in range(feet.shape[1])], axis=1)
    speed = np.linalg.norm(feet_v, axis=2)
    contact = contact_labels(feet[:, :, 2], speed, dt)
    gyro = take["gyro_grid"] - take["gyro_grid"][still(take, dt)].mean(axis=0)
    checks = {"floor_m": floor,
              "rate_minus_gyro_rms_radps": float(np.sqrt(np.mean(np.sum((w_b - gyro) ** 2, axis=1)))),
              "gyro_rms_radps": float(np.sqrt(np.mean(np.sum(gyro ** 2, axis=1)))),
              "stance_share": contact.mean(axis=0).tolist(),
              "stance_speed_median_mps": float(np.median(speed[contact])),
              "stance_speed_p95_mps": float(np.percentile(speed[contact], 95)),
              "stance_height_p95_m": [float(np.percentile(feet[contact[:, f], f, 2], 95))
                                      for f in range(feet.shape[1])],
              "imu_height_range_m": [float(p[:, 2].min()), float(p[:, 2].max())]}
    return {"R_WB": R, "p": p, "v_w": v_w, "v_b": np.einsum("kji,kj->ki", R, v_w), "w_b": w_b, "feet": feet,
            "feet_v": feet_v, "contact": contact, "kernel": kernel(dt), "checks": checks}


def store_extra(take: dict, truth_: dict, calibration: dict, robot: object) -> dict:
    """
    The take's groups for the store: its frames as recorded (data/mocap) and its truth on the grid (data/state).
    """
    first_s = take["interval_ns"][0] * 1e-9
    mocap = ({"rigid_body": take["rigid_body"], "axes": "Motive's Y-up: x forward, y up, z right",
              "take": dict(take["info"]), "frames": take["frames"], "missing_frames": take["missing"],
              "description": "the take's frames as exported, their time on the log's clock from its first cycle"},
             {"t_s": (take["start"] + take["t"] + take["offset"] - first_s, {"units": "s"}),
              "quat_xyzw": (take["quat_xyzw"], {"units": "1"}), "position_m": (take["position_m"], {"units": "m"})})
    names = list(robot.contact_names)
    state = ({"contacts": names, "velocity_kernel": truth_["kernel"].tolist(),
              "imu_rpy_rad": [float(v) for v in robot.imu_rpy_rad],
              "description": "the pelvis IMU's pose and twist and the contact points from the take, on the grid "
                             "(scripts/mocap_truth.py)", "floor_m": truth_["checks"]["floor_m"]},
             {"base_pos_w": (truth_["p"], {"units": "m"}), "base_rot_wb": (truth_["R_WB"], {"units": "1"}),
              "base_linvel_w": (truth_["v_w"], {"units": "m/s"}), "base_linvel_b": (truth_["v_b"], {"units": "m/s"}),
              "base_angvel_b": (truth_["w_b"], {"units": "rad/s"}), "foot_pos_w": (truth_["feet"], {"units": "m"}),
              "foot_contact_pos_w": (truth_["feet"], {"units": "m"}),
              "foot_contact_vel_w": (truth_["feet_v"], {"units": "m/s"}),
              "contact": (truth_["contact"].astype(np.uint8), {"units": "1"})})
    return {"groups": {"data/mocap": mocap, "data/state": state},
            "attrs": {"take": {"member": take["member"], "offset_s": take["offset"],
                               "correlation": take["correlation"], "checks": truth_["checks"]},
                      "calibration": calibration_attrs(calibration)}}
