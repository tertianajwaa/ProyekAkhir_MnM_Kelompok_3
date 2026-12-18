"""Canonical 19-channel 50 Hz feature extraction matching app/src/engine/features19.ts."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

FEATURE_SCHEMA_VERSION = "signa-19ch-50hz-v1"
FEATURE_CHANNELS = 19
WINDOW_FRAMES = 50
TARGET_HZ = 50
TRANSITION_LABEL_ID = "__TRANSISI__"

_RAD_TO_DEG = 180.0 / math.pi
_DT_TARGET_MS = 1000.0 / TARGET_HZ  # 20.0 ms
_DT_TARGET_SEC = _DT_TARGET_MS / 1000.0  # 0.02 s


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def normalize_quat(q: Sequence[float]) -> tuple[float, float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-8:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / n, x / n, y / n, z / n)


def quat_conj(q: Sequence[float]) -> tuple[float, float, float, float]:
    w, x, y, z = normalize_quat(q)
    return (w, -x, -y, -z)


def quat_mul(
    q1: Sequence[float],
    q2: Sequence[float],
) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def nlerp_quat(
    q0: Sequence[float],
    q1: Sequence[float],
    alpha: float,
) -> tuple[float, float, float, float]:
    a0 = normalize_quat(q0)
    a1 = normalize_quat(q1)
    dot = a0[0] * a1[0] + a0[1] * a1[1] + a0[2] * a1[2] + a0[3] * a1[3]
    sign = -1.0 if dot < 0.0 else 1.0
    return normalize_quat(
        (
            a0[0] + (a1[0] * sign - a0[0]) * alpha,
            a0[1] + (a1[1] * sign - a0[1]) * alpha,
            a0[2] + (a1[2] * sign - a0[2]) * alpha,
            a0[3] + (a1[3] * sign - a0[3]) * alpha,
        )
    )


def rotate_vec_by_quat(
    v: Sequence[float],
    q: Sequence[float] | None,
) -> tuple[float, float, float]:
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    if q is None:
        return (vx, vy, vz)
    w, qx, qy, qz = normalize_quat(q)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + w * tx + (qy * tz - qz * ty),
        vy + w * ty + (qz * tx - qx * tz),
        vz + w * tz + (qx * ty - qy * tx),
    )


def gravity_in_sensor_frame(q: Sequence[float]) -> tuple[float, float, float]:
    qw, qx, qy, qz = normalize_quat(q)
    return (
        2.0 * (qx * qz - qw * qy),
        2.0 * (qw * qx + qy * qz),
        qw * qw - qx * qx - qy * qy + qz * qz,
    )


def signed_angular_vel_deg_per_sec(
    q_prev: Sequence[float],
    q_curr: Sequence[float],
    dt_sec: float,
) -> tuple[float, float, float]:
    pw, px, py, pz = normalize_quat(q_prev)
    cw, cx, cy, cz = normalize_quat(q_curr)
    # d = conj(q_prev) * q_curr
    dw = pw * cw + px * cx + py * cy + pz * cz
    dx = pw * cx - px * cw - py * cz + pz * cy
    dy = pw * cy + px * cz - py * cw - pz * cx
    dz = pw * cz - px * cy + py * cx - pz * cw
    if dw < 0.0:
        dw, dx, dy, dz = -dw, -dx, -dy, -dz
    s = math.sqrt(dx * dx + dy * dy + dz * dz)
    if s < 1e-7 or dt_sec <= 0.0:
        return (0.0, 0.0, 0.0)
    angle_deg = 2.0 * math.atan2(s, dw) * _RAD_TO_DEG
    scale = angle_deg / dt_sec / s
    return (dx * scale, dy * scale, dz * scale)


def resample_clip_to_50hz(frames: list[dict]) -> list[dict]:
    """Resample variable-rate CompactFrames onto a uniform 50 Hz (20 ms) grid."""
    if not frames:
        return []
    if len(frames) == 1:
        f = frames[0]
        return [
            {
                "tMs": 0.0,
                "jari": [float(v) for v in f["jari"]],
                "q": list(normalize_quat(f["q"])) if f.get("q") is not None else None,
                "a": [float(v) for v in f["a"]] if f.get("a") is not None else None,
                "g": float(f.get("g") or 0.0),
            }
        ]

    sorted_frames = sorted(frames, key=lambda item: float(item["tMs"]))
    t0 = float(sorted_frames[0]["tMs"])
    duration = max(0.0, float(sorted_frames[-1]["tMs"]) - t0)
    count = max(2, int(math.floor(duration / _DT_TARGET_MS)) + 1)
    out: list[dict] = []

    idx = 0
    n_src = len(sorted_frames)
    for k in range(count):
        target_t = k * _DT_TARGET_MS
        while idx < n_src - 2 and float(sorted_frames[idx + 1]["tMs"]) - t0 < target_t:
            idx += 1
        f0 = sorted_frames[idx]
        f1 = sorted_frames[min(n_src - 1, idx + 1)]
        t_a = float(f0["tMs"]) - t0
        t_b = float(f1["tMs"]) - t0
        span = t_b - t_a
        alpha = _clamp((target_t - t_a) / span, 0.0, 1.0) if span > 1e-6 else 0.0

        j0 = f0["jari"]
        j1 = f1["jari"]
        jari = [float(j0[j]) + (float(j1[j]) - float(j0[j])) * alpha for j in range(5)]

        q0 = f0.get("q")
        q1 = f1.get("q")
        q_interp: list[float] | None
        if q0 is not None and q1 is not None:
            q_interp = list(nlerp_quat(q0, q1, alpha))
        elif q0 is not None:
            q_interp = list(normalize_quat(q0))
        elif q1 is not None:
            q_interp = list(normalize_quat(q1))
        else:
            q_interp = None

        a0 = f0.get("a")
        a1 = f1.get("a")
        a_interp: list[float] | None
        if a0 is not None and a1 is not None:
            a_interp = [
                float(a0[0]) + (float(a1[0]) - float(a0[0])) * alpha,
                float(a0[1]) + (float(a1[1]) - float(a0[1])) * alpha,
                float(a0[2]) + (float(a1[2]) - float(a0[2])) * alpha,
            ]
        elif a0 is not None:
            a_interp = [float(a0[0]), float(a0[1]), float(a0[2])]
        elif a1 is not None:
            a_interp = [float(a1[0]), float(a1[1]), float(a1[2])]
        else:
            a_interp = None

        g0 = float(f0.get("g") or 0.0)
        g1 = float(f1.get("g") or 0.0)
        g_interp = g0 + (g1 - g0) * alpha

        out.append(
            {
                "tMs": target_t,
                "jari": jari,
                "q": q_interp,
                "a": a_interp,
                "g": g_interp,
            }
        )

    return out


def extract_window_19x50(
    frames_50hz: list[dict],
    q_m: list[float] | None,
    start_idx: int = 0,
) -> np.ndarray:
    """Extract canonical [19, 50] float32 channel-first feature window."""
    out = np.zeros((FEATURE_CHANNELS, WINDOW_FRAMES), dtype=np.float32)
    n = len(frames_50hz)
    if n == 0:
        return out

    q_map = normalize_quat(q_m) if q_m is not None else None

    for t in range(WINDOW_FRAMES):
        idx_curr = max(0, min(n - 1, start_idx + t))
        idx_prev = max(0, min(n - 1, start_idx + t - 1))
        curr = frames_50hz[idx_curr]
        prev = frames_50hz[idx_prev]

        curr_jari = curr["jari"]
        prev_jari = prev["jari"]

        # Channels 0..4: Calibrated finger flex [0, 1]
        for i in range(5):
            out[i, t] = _clamp(float(curr_jari[i]) / 100.0, 0.0, 1.0)

        # Channels 5..9: Finger flex velocity [-1, 1]
        for i in range(5):
            if t == 0 and idx_curr == idx_prev:
                vel = 0.0
            else:
                vel = (float(curr_jari[i]) - float(prev_jari[i])) / (_DT_TARGET_SEC * 250.0)
            out[5 + i, t] = _clamp(vel, -1.0, 1.0)

        curr_q = curr.get("q")
        prev_q = prev.get("q")

        # Channels 10..12: Gravity vector in calibrated hand frame [-1, 1]
        if curr_q is not None:
            g_hand = rotate_vec_by_quat(gravity_in_sensor_frame(curr_q), q_map)
            out[10, t] = _clamp(g_hand[0], -1.0, 1.0)
            out[11, t] = _clamp(g_hand[1], -1.0, 1.0)
            out[12, t] = _clamp(g_hand[2], -1.0, 1.0)

        # Channels 13..15: Signed angular velocity in calibrated hand frame [-1, 1]
        if curr_q is not None and prev_q is not None and not (t == 0 and idx_curr == idx_prev):
            w_sensor = signed_angular_vel_deg_per_sec(prev_q, curr_q, _DT_TARGET_SEC)
            w_hand = rotate_vec_by_quat(w_sensor, q_map)
            out[13, t] = _clamp(w_hand[0] / 300.0, -1.0, 1.0)
            out[14, t] = _clamp(w_hand[1] / 300.0, -1.0, 1.0)
            out[15, t] = _clamp(w_hand[2] / 300.0, -1.0, 1.0)

        # Channels 16..18: Linear acceleration in calibrated hand frame [-1, 1]
        curr_a = curr.get("a")
        if curr_a is not None:
            a_hand = rotate_vec_by_quat(curr_a, q_map)
            out[16, t] = _clamp(a_hand[0] / 1.5, -1.0, 1.0)
            out[17, t] = _clamp(a_hand[1] / 1.5, -1.0, 1.0)
            out[18, t] = _clamp(a_hand[2] / 1.5, -1.0, 1.0)

    return out


def find_active_center(frames_50hz: list[dict], kind: str) -> int:
    """Locate the center frame index of the active gesture core."""
    n = len(frames_50hz)
    if n <= 2:
        return n // 2

    jari_arr = np.array([f["jari"] for f in frames_50hz], dtype=np.float64)

    if kind == "dinamis":
        energy = np.zeros(n, dtype=np.float64)
        for t in range(n):
            f = frames_50hz[t]
            g_val = abs(float(f.get("g") or 0.0))
            w_mag = 0.0
            if t > 0 and f.get("q") is not None and frames_50hz[t - 1].get("q") is not None:
                w = signed_angular_vel_deg_per_sec(frames_50hz[t - 1]["q"], f["q"], _DT_TARGET_SEC)
                w_mag = math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
            gyro_term = max(g_val, w_mag) / 300.0

            a = f.get("a")
            accel_term = (
                math.sqrt(float(a[0]) ** 2 + float(a[1]) ** 2 + float(a[2]) ** 2) / 1.5
                if a is not None
                else 0.0
            )
            finger_term = (
                float(np.mean(np.abs(jari_arr[t] - jari_arr[t - 1]))) / (_DT_TARGET_SEC * 250.0)
                if t > 0
                else 0.0
            )
            energy[t] = gyro_term + accel_term + finger_term

        # 400 ms
        idx_k = np.arange(-10, 11, dtype=np.float64)
        kernel = np.exp(-0.5 * (idx_k / 5.0) ** 2)
        kernel /= float(np.sum(kernel))
        pad = len(kernel) // 2
        smoothed = np.convolve(np.pad(energy, pad, mode="edge"), kernel, mode="valid")
        peak = float(np.max(smoothed))
        if peak < 1e-6:
            return n // 2
        top_idx = np.where(smoothed >= peak * 0.999)[0]
        return int(round(float(np.mean(top_idx))))

    # static gesture
    # and only shift via rest-baseline deviation when BOTH start and end margins agree on
    # a shared rest pose
    edge_k = max(1, min(5, n // 10))
    start_jari = np.median(jari_arr[:edge_k], axis=0)
    end_jari = np.median(jari_arr[n - edge_k :], axis=0)
    edge_agreement = float(np.mean(np.abs(start_jari - end_jari)))
    rest_jari = 0.5 * (start_jari + end_jari)
    pose_dev = np.mean(np.abs(jari_arr - rest_jari), axis=1)

    vel_norm = np.zeros(n, dtype=np.float64)
    for t in range(n):
        finger_vel = float(np.mean(np.abs(jari_arr[t] - jari_arr[t - 1]))) if t > 0 else 0.0
        g_val = abs(float(frames_50hz[t].get("g") or 0.0))
        vel_norm[t] = (finger_vel / 5.0) + (g_val / 40.0)

    stability = 1.0 / (1.0 + vel_norm * vel_norm)
    win = min(WINDOW_FRAMES, n)

    if edge_agreement < 8.0 and float(np.max(pose_dev)) >= 15.0:
        score = pose_dev * stability
        win_sums = np.convolve(score, np.ones(win, dtype=np.float64), mode="valid")
        best = float(np.max(win_sums))
        if best < 1e-8:
            return n // 2
        top_starts = np.where(win_sums >= best * 0.99)[0]
        return int(round(float(np.mean(top_starts)) + win // 2))

    # Burst-mode static hold (possibly with mild drift or trailing hand-lowering)
    stab_win = np.convolve(stability, np.ones(win, dtype=np.float64) / float(win), mode="valid")
    centers = np.arange(len(stab_win), dtype=np.float64) + (win // 2)
    sigma_c = max(1.0, 0.35 * n)
    prior = np.exp(-0.5 * ((centers - (n / 2.0)) / sigma_c) ** 2)
    combined = stab_win * prior
    best = float(np.max(combined))
    if best < 1e-8:
        return n // 2
    top_idx = np.where(combined >= best * 0.999)[0]
    return int(round(float(np.mean(top_idx)) + win // 2))


def extract_clip_windows(
    clip: dict,
    kind: str,
    jitter_frames: int = 0,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """Resample a clip and extract one or more [19, 50] float32 feature windows."""
    raw_frames = clip.get("frames") or []
    if not raw_frames:
        return []

    frames_50hz = resample_clip_to_50hz(raw_frames)
    q_m = clip["qM"] if "qM" in clip else clip.get("q_m")
    label_id = clip.get("labelId") if "labelId" in clip else clip.get("label_id")
    n = len(frames_50hz)

    is_transition = (kind == "transisi") or (label_id == TRANSITION_LABEL_ID)
    if is_transition:
        if n < WINDOW_FRAMES:
            return [extract_window_19x50(frames_50hz, q_m, start_idx=0)]

        max_start = n - WINDOW_FRAMES
        base_starts = list(range(0, max_start + 1, WINDOW_FRAMES))
        gen = rng if rng is not None else np.random.default_rng()
        windows: list[np.ndarray] = []
        for s in base_starts:
            start_idx = s
            if jitter_frames > 0:
                delta = int(gen.integers(-jitter_frames, jitter_frames + 1))
                start_idx = max(0, min(max_start, s + delta))
            windows.append(extract_window_19x50(frames_50hz, q_m, start_idx=start_idx))
        return windows

    center = find_active_center(frames_50hz, kind)
    start_idx = center - WINDOW_FRAMES // 2
    if jitter_frames > 0:
        gen = rng if rng is not None else np.random.default_rng()
        start_idx += int(gen.integers(-jitter_frames, jitter_frames + 1))

    if n >= WINDOW_FRAMES:
        start_idx = max(0, min(n - WINDOW_FRAMES, start_idx))
    else:
        start_idx = 0

    return [extract_window_19x50(frames_50hz, q_m, start_idx=start_idx)]
