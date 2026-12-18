"""Multi-user data augmentations and synthetic transition generation."""

from __future__ import annotations

import math

import numpy as np

from signa_trainer.features import (
    FEATURE_CHANNELS,
    WINDOW_FRAMES,
    find_active_center,
    nlerp_quat,
    normalize_quat,
    quat_conj,
    quat_mul,
    resample_clip_to_50hz,
    rotate_vec_by_quat,
    signed_angular_vel_deg_per_sec,
)

_DT_TARGET_MS = 20.0
_DT_TARGET_SEC = 0.02


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _random_mounting_quat(rng: np.random.Generator, max_deg: float = 10.0) -> tuple[float, float, float, float]:
    axis = rng.normal(0.0, 1.0, size=3)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        axis = axis / norm
    angle_rad = math.radians(float(rng.uniform(-max_deg, max_deg)))
    half = 0.5 * angle_rad
    s = math.sin(half)
    return normalize_quat((math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s))


def _smooth_noise(
    rng: np.random.Generator,
    n_frames: int,
    n_channels: int,
    sigma: float,
    kernel_len: int = 9,
) -> np.ndarray:
    """Generate temporally smooth Gaussian-filtered noise so finite derivatives stay well-behaved."""
    if n_frames <= 0 or sigma <= 0.0:
        return np.zeros((max(0, n_frames), n_channels), dtype=np.float64)

    raw = rng.normal(0.0, sigma, size=(n_frames, n_channels))
    if n_frames == 1 or kernel_len <= 1:
        return raw

    half = kernel_len // 2
    idx = np.arange(-half, half + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (idx / max(1.0, half / 2.0)) ** 2)
    kernel /= float(np.sum(kernel))

    out = np.empty_like(raw)
    for ch in range(n_channels):
        padded = np.pad(raw[:, ch], half, mode="edge")
        out[:, ch] = np.convolve(padded, kernel, mode="valid")
    return out


def augment_clip_frames(frames_50hz: list[dict], rng: np.random.Generator) -> list[dict]:
    """Apply calibration-robust multi-user sensor augmentations to a 50 Hz clip.

    Transformations:
    - Speed time-warp in [0.75, 1.30], re-resampled onto 50 Hz grid (g scaled by speed, a by speed**1.5)
    - Nonlinear finger curve warp (gamma in [0.72, 1.40]) simulating sensor/glove slippage across calibrations
    - Wider global + per-finger calibration gain/offset shifts simulating looser/tighter open-fist calibration
    - Wider 3D sensor mounting / axis-calibration quaternion perturbation (±22°) applied consistently to q and a
    - Temporally smooth low-amplitude frame-space sensor noise (prevents finite-difference velocity blow-up)
    """
    if not frames_50hz:
        return []

    # 1. Speed time-warp [0.75, 1.30]
    speed = float(rng.uniform(0.75, 1.30))
    accel_scale = _clamp(speed**1.5, 0.5, 2.0)
    t0 = float(frames_50hz[0]["tMs"])
    warped_input: list[dict] = []
    for f in frames_50hz:
        src_a = f.get("a")
        scaled_a = (
            [float(src_a[0]) * accel_scale, float(src_a[1]) * accel_scale, float(src_a[2]) * accel_scale]
            if src_a is not None
            else None
        )
        warped_input.append(
            {
                "tMs": (float(f["tMs"]) - t0) / speed,
                "jari": [float(v) for v in f["jari"]],
                "q": list(normalize_quat(f["q"])) if f.get("q") is not None else None,
                "a": scaled_a,
                "g": float(f.get("g") or 0.0) * speed,
            }
        )
    resampled = resample_clip_to_50hz(warped_input)
    n = len(resampled)

    finger_gammas = rng.uniform(0.72, 1.40, size=5)
    global_scale = float(rng.uniform(0.88, 1.12))
    global_offset = float(rng.uniform(-7.0, 7.0))
    finger_scales = rng.uniform(0.82, 1.18, size=5) * global_scale
    finger_offsets = rng.uniform(-8.0, 8.0, size=5) + global_offset

    # 3. Wider consistent 3D mounting / qM perturbation (±22°)
    # Sensor-frame vectors rotate by R(q_delta), so:
    #   a' = rotate_vec_by_quat(a, q_delta)
    #   q' = q * conj(q_delta) -> R(q')^T = R(q_delta) * R(q)^T
    q_delta = _random_mounting_quat(rng, max_deg=22.0)
    q_delta_conj = quat_conj(q_delta)

    jari_noise_seq = _smooth_noise(rng, n, 5, sigma=0.8, kernel_len=9)
    quat_tangent_seq = _smooth_noise(rng, n, 3, sigma=0.003, kernel_len=9)
    accel_noise_seq = _smooth_noise(rng, n, 3, sigma=0.015 * 1.5, kernel_len=9)
    gyro_noise_seq = _smooth_noise(rng, n, 1, sigma=0.015 * 300.0, kernel_len=9)

    augmented: list[dict] = []
    for idx, f in enumerate(resampled):
        jari = []
        for j in range(5):
            norm_v = _clamp(float(f["jari"][j]) / 100.0, 0.0, 1.0)
            warped_v = (norm_v ** float(finger_gammas[j])) * 100.0
            jari.append(
                _clamp(
                    warped_v * float(finger_scales[j])
                    + float(finger_offsets[j])
                    + float(jari_noise_seq[idx, j]),
                    0.0,
                    100.0,
                )
            )

        q_out: list[float] | None = None
        if f.get("q") is not None:
            q_rot = quat_mul(normalize_quat(f["q"]), q_delta_conj)
            wx, wy, wz = (
                float(quat_tangent_seq[idx, 0]),
                float(quat_tangent_seq[idx, 1]),
                float(quat_tangent_seq[idx, 2]),
            )
            q_jit = normalize_quat((1.0, 0.5 * wx, 0.5 * wy, 0.5 * wz))
            q_out = list(normalize_quat(quat_mul(q_rot, q_jit)))

        a_out: list[float] | None = None
        if f.get("a") is not None:
            a_rot = rotate_vec_by_quat(f["a"], q_delta)
            a_out = [
                a_rot[0] + float(accel_noise_seq[idx, 0]),
                a_rot[1] + float(accel_noise_seq[idx, 1]),
                a_rot[2] + float(accel_noise_seq[idx, 2]),
            ]

        g_out = max(0.0, float(f.get("g") or 0.0) + float(gyro_noise_seq[idx, 0]))

        augmented.append(
            {
                "tMs": float(f["tMs"]),
                "jari": jari,
                "q": q_out,
                "a": a_out,
                "g": g_out,
            }
        )

    return augmented


def augment_tensor_19x50(
    x: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.015,
    channel_drop_prob: float = 0.05,
) -> np.ndarray:
    """Apply normalized tensor-space Gaussian noise and random channel dropout to a [19, 50] feature window."""
    out = np.array(x, dtype=np.float32, copy=True)
    if out.shape != (FEATURE_CHANNELS, WINDOW_FRAMES):
        raise ValueError(f"Expected shape {(FEATURE_CHANNELS, WINDOW_FRAMES)}, got {out.shape}")

    if noise_std > 0.0:
        out += rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)

    out[0:5, :] = np.clip(out[0:5, :], 0.0, 1.0)
    out[5:19, :] = np.clip(out[5:19, :], -1.0, 1.0)

    if channel_drop_prob > 0.0:
        drop_mask = rng.random(FEATURE_CHANNELS) < channel_drop_prob
        out[drop_mask, :] = 0.0

    return out


def _extract_active_core_50(frames_50hz: list[dict], kind: str) -> list[dict]:
    n = len(frames_50hz)
    if n == 0:
        return []
    center = find_active_center(frames_50hz, kind)
    start = center - WINDOW_FRAMES // 2
    if n >= WINDOW_FRAMES:
        start = max(0, min(n - WINDOW_FRAMES, start))
        return [frames_50hz[start + i] for i in range(WINDOW_FRAMES)]
    return [frames_50hz[max(0, min(n - 1, start + i))] for i in range(WINDOW_FRAMES)]


def _blend_frame(fa: dict, fb: dict, alpha: float, t_ms: float) -> dict:
    jari = [
        _clamp(float(fa["jari"][j]) + (float(fb["jari"][j]) - float(fa["jari"][j])) * alpha, 0.0, 100.0)
        for j in range(5)
    ]

    qa = fa.get("q")
    qb = fb.get("q")
    q_out: list[float] | None
    if qa is not None and qb is not None:
        q_out = list(nlerp_quat(qa, qb, alpha))
    elif qa is not None:
        q_out = list(normalize_quat(qa))
    elif qb is not None:
        q_out = list(normalize_quat(qb))
    else:
        q_out = None

    aa = fa.get("a")
    ab = fb.get("a")
    a_out: list[float] | None
    if aa is not None and ab is not None:
        a_out = [
            float(aa[0]) + (float(ab[0]) - float(aa[0])) * alpha,
            float(aa[1]) + (float(ab[1]) - float(aa[1])) * alpha,
            float(aa[2]) + (float(ab[2]) - float(aa[2])) * alpha,
        ]
    elif aa is not None:
        a_out = [float(aa[0]), float(aa[1]), float(aa[2])]
    elif ab is not None:
        a_out = [float(ab[0]), float(ab[1]), float(ab[2])]
    else:
        a_out = None

    g_a = float(fa.get("g") or 0.0)
    g_b = float(fb.get("g") or 0.0)
    g_out = max(0.0, g_a + (g_b - g_a) * alpha)
    return {
        "tMs": t_ms,
        "jari": jari,
        "q": q_out,
        "a": a_out,
        "g": g_out,
    }


def make_synthetic_transition(
    frames_a: list[dict],
    kind_a: str,
    frames_b: list[dict],
    kind_b: str,
    rng: np.random.Generator,
) -> list[dict]:
    """Splice last 25 frames of A's 50-frame active core with first 25 frames of B's active core.

    Applies a 6-frame linear blend across the seam (indices 22..27) so transitions remain smooth
    and physically plausible rather than hard discontinuities or rest-tail splices.
    """
    core_a = _extract_active_core_50(frames_a, kind_a)
    core_b = _extract_active_core_50(frames_b, kind_b)
    if not core_a or not core_b:
        return []

    half = WINDOW_FRAMES // 2  # 25
    blend_len = 6
    blend_half = blend_len // 2  # 3
    blend_start = half - blend_half  # 22
    blend_end = half + blend_half  # 28

    # Mild monotonic perturbation on blend ramp keeps synthetic seams slightly diverse
    jitter = rng.uniform(-0.02, 0.02, size=blend_len)
    alphas = sorted(
        _clamp(((idx + 1) / (blend_len + 1)) + float(jitter[idx]), 0.02, 0.98)
        for idx in range(blend_len)
    )

    out: list[dict] = []
    for k in range(WINDOW_FRAMES):
        t_ms = k * _DT_TARGET_MS
        if k < blend_start:
            src = core_a[half + k]
            frame = _blend_frame(src, src, 0.0, t_ms)
        elif k >= blend_end:
            src = core_b[k - half]
            frame = _blend_frame(src, src, 0.0, t_ms)
        else:
            fa = core_a[min(WINDOW_FRAMES - 1, half + k)]
            fb = core_b[max(0, k - half)]
            alpha = alphas[k - blend_start]
            frame = _blend_frame(fa, fb, alpha, t_ms)
        out.append(frame)

    for k in range(blend_start, min(WINDOW_FRAMES, blend_end + 1)):
        if k > 0 and out[k]["q"] is not None and out[k - 1]["q"] is not None:
            w = signed_angular_vel_deg_per_sec(out[k - 1]["q"], out[k]["q"], _DT_TARGET_SEC)
            w_mag = math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
            out[k]["g"] = max(float(out[k].get("g") or 0.0), w_mag)

    return out
