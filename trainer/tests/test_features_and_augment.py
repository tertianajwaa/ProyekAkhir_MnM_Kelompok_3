"""Tests for Stage 2 19-channel feature parity, active centering, and augmentations."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from signa_trainer.augment import augment_clip_frames, make_synthetic_transition
from signa_trainer.features import (
    FEATURE_CHANNELS,
    FEATURE_SCHEMA_VERSION,
    TARGET_HZ,
    TRANSITION_LABEL_ID,
    WINDOW_FRAMES,
    extract_clip_windows,
    extract_window_19x50,
    find_active_center,
    resample_clip_to_50hz,
)

GOLDEN_PATH = Path(__file__).resolve().parents[2] / "shared" / "golden_frames_v1.json"


def _make_frame(
    t_ms: float,
    jari: list[float],
    q: list[float] | None = None,
    a: list[float] | None = None,
    g: float = 0.0,
) -> dict:
    return {
        "tMs": float(t_ms),
        "jari": [float(v) for v in jari],
        "q": [float(v) for v in q] if q is not None else [1.0, 0.0, 0.0, 0.0],
        "a": [float(v) for v in a] if a is not None else [0.0, 0.0, 0.0],
        "g": float(g),
    }


def test_cross_language_golden_parity() -> None:
    assert FEATURE_SCHEMA_VERSION == "signa-19ch-50hz-v1"
    assert FEATURE_CHANNELS == 19
    assert WINDOW_FRAMES == 50
    assert TARGET_HZ == 50

    with GOLDEN_PATH.open("r", encoding="utf-8") as fh:
        golden = json.load(fh)

    resampled = resample_clip_to_50hz(golden["frames"])
    out = extract_window_19x50(resampled, golden["qM"], start_idx=golden["startIdx"])

    assert out.shape == (19, 50)
    assert out.dtype == np.float32

    expected = np.array(golden["expected_ch_first"], dtype=np.float32)
    max_abs_diff = float(np.max(np.abs(out.reshape(-1) - expected)))
    assert max_abs_diff < 1e-4, f"Golden parity diff too high: {max_abs_diff}"


def test_25hz_resample_and_dynamic_active_center() -> None:
    # 25 Hz (dt = 40 ms) clip over 0..2000 ms with motion peak at t = 900 ms
    frames_25hz: list[dict] = []
    for i in range(51):
        t_ms = i * 40.0
        env = math.exp(-0.5 * ((t_ms - 900.0) / 90.0) ** 2)
        sig = 1.0 / (1.0 + math.exp(-(t_ms - 900.0) / 70.0))
        angle = 0.5 * sig
        q = [math.cos(angle / 2.0), 0.0, math.sin(angle / 2.0), 0.0]
        jari = [20.0 + 60.0 * sig for _ in range(5)]
        a = [0.9 * env, -0.35 * env, 0.2 * env]
        g = 140.0 * env
        frames_25hz.append(_make_frame(t_ms, jari=jari, q=q, a=a, g=g))

    resampled = resample_clip_to_50hz(frames_25hz)
    assert len(resampled) == 101  # 0..2000 ms at 20 ms step

    center = find_active_center(resampled, "dinamis")
    assert abs(center - 45) <= 3, f"Expected active center near 45, got {center}"


def test_transition_continuous_slicing() -> None:
    # 10-second (500-frame) 50 Hz __TRANSISI__ clip
    frames_50hz = [
        _make_frame(
            t_ms=i * 20.0,
            jari=[float((i * 100.0) / 500.0)] * 5,
            q=[1.0, 0.0, 0.0, 0.0],
            a=[0.0, 0.0, 0.0],
            g=15.0,
        )
        for i in range(500)
    ]
    clip = {
        "labelId": TRANSITION_LABEL_ID,
        "qM": [1.0, 0.0, 0.0, 0.0],
        "frames": frames_50hz,
    }

    windows = extract_clip_windows(clip, "transisi")
    assert len(windows) == 10
    for idx, w in enumerate(windows):
        assert w.shape == (19, 50)
        assert w.dtype == np.float32
        expected_start_finger = (idx * 50) / 500.0
        assert abs(float(w[0, 0]) - expected_start_finger) < 1e-3


def test_multi_user_augmentations_stay_valid() -> None:
    frames_50hz: list[dict] = []
    for i in range(60):
        t_ms = i * 20.0
        angle = 0.02 * i
        q = [math.cos(angle), 0.5 * math.sin(angle), 0.5 * math.sin(angle), math.sqrt(0.5) * math.sin(angle)]
        norm = math.sqrt(sum(c * c for c in q))
        q = [c / norm for c in q]
        jari = [
            max(0.0, min(100.0, 10.0 + i * 1.2)),
            max(0.0, min(100.0, 95.0 - i * 1.1)),
            50.0,
            2.0,
            98.0,
        ]
        a = [0.2 * math.sin(i * 0.1), -0.15 * math.cos(i * 0.1), 0.05]
        frames_50hz.append(_make_frame(t_ms, jari=jari, q=q, a=a, g=25.0))

    for seed in range(20):
        rng = np.random.default_rng(seed)
        aug = augment_clip_frames(frames_50hz, rng)
        assert len(aug) >= 2
        for f in aug:
            assert len(f["jari"]) == 5
            for finger_val in f["jari"]:
                assert 0.0 <= finger_val <= 100.0
            assert f["q"] is not None
            q_norm = float(np.linalg.norm(np.array(f["q"], dtype=np.float64)))
            assert abs(q_norm - 1.0) < 1e-4

        feat = extract_window_19x50(aug, q_m=[1.0, 0.0, 0.0, 0.0], start_idx=0)
        assert feat.shape == (19, 50)
        assert feat.dtype == np.float32
        assert np.all(np.isfinite(feat))


def test_synthetic_transition_splices_active_cores() -> None:
    # Clip A: active [0,0,0,0,0] surrounded by rest [50,50,50,50,50]
    clip_a: list[dict] = []
    for i in range(140):
        jari = [0.0] * 5 if 30 <= i < 90 else [50.0] * 5
        clip_a.append(_make_frame(i * 20.0, jari=jari, q=[1.0, 0.0, 0.0, 0.0], a=[0.0, 0.0, 0.0], g=0.0))

    # Clip B: active [100,100,100,100,100] surrounded by rest [50,50,50,50,50]
    clip_b: list[dict] = []
    for i in range(140):
        jari = [100.0] * 5 if 50 <= i < 110 else [50.0] * 5
        clip_b.append(_make_frame(i * 20.0, jari=jari, q=[0.9238795, 0.0, 0.3826834, 0.0], a=[0.0, 0.0, 0.0], g=0.0))

    rng = np.random.default_rng(123)
    spliced = make_synthetic_transition(clip_a, "statis", clip_b, "statis", rng)

    assert len(spliced) == WINDOW_FRAMES
    assert all(v <= 15.0 for v in spliced[0]["jari"]), f"Expected start near 0, got {spliced[0]['jari']}"
    assert all(v >= 85.0 for v in spliced[-1]["jari"]), f"Expected end near 100, got {spliced[-1]['jari']}"

    # Verify smooth 6-frame blend across the seam (indices 22..27)
    seam_vals = [spliced[k]["jari"][0] for k in range(21, 29)]
    assert seam_vals[0] <= 15.0
    assert seam_vals[-1] >= 85.0
    for left, right in zip(seam_vals, seam_vals[1:]):
        assert left <= right + 1e-6

    for f in spliced:
        assert f["q"] is not None
        assert abs(float(np.linalg.norm(f["q"])) - 1.0) < 1e-4


def test_dynamic_active_center_ignores_brief_spike() -> None:
    # Real 400 ms dynamic sign centered at frame 70 vs brief 2-frame jitter spike at frame 15
    frames_50hz: list[dict] = []
    for i in range(120):
        t_ms = i * 20.0
        env = math.exp(-0.5 * ((i - 70.0) / 8.0) ** 2)
        g = 110.0 * env
        a = [0.6 * env, 0.0, 0.0]
        if i in (15, 16):
            # Brief 2-frame spike with higher instantaneous peak than the real gesture
            g = 260.0
            a = [1.4, 0.0, 0.0]
        frames_50hz.append(_make_frame(t_ms, jari=[50.0] * 5, q=[1.0, 0.0, 0.0, 0.0], a=a, g=g))

    center = find_active_center(frames_50hz, "dinamis")
    assert abs(center - 70) <= 3, f"Brief 2-frame spike hijacked dynamic center: got {center}"


def test_stationary_augmentation_does_not_blow_up_velocities() -> None:
    # Completely stationary 70-frame clip at 50 Hz
    stationary = [
        _make_frame(
            t_ms=i * 20.0,
            jari=[40.0, 60.0, 20.0, 80.0, 50.0],
            q=[0.9659258, 0.0, 0.2588190, 0.0],
            a=[0.0, 0.0, 0.0],
            g=0.0,
        )
        for i in range(70)
    ]

    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        aug = augment_clip_frames(stationary, rng)
        feat = extract_window_19x50(aug, q_m=[1.0, 0.0, 0.0, 0.0], start_idx=0)
        finger_vel = feat[5:10, :]
        ang_vel = feat[13:16, :]

        assert float(np.std(finger_vel)) < 0.05, f"Seed {seed}: finger vel std={np.std(finger_vel):.4f}"
        assert float(np.max(np.abs(finger_vel))) < 0.25, f"Seed {seed}: finger vel max={np.max(np.abs(finger_vel)):.4f}"
        assert float(np.std(ang_vel)) < 0.05, f"Seed {seed}: ang vel std={np.std(ang_vel):.4f}"
        assert float(np.max(np.abs(ang_vel))) < 0.25, f"Seed {seed}: ang vel max={np.max(np.abs(ang_vel)):.4f}"


def test_static_active_center_handles_drift_and_trailing_lower() -> None:
    # Case 1: Full-clip static pose with mild finger + wrist drift
    drifting = []
    for i in range(120):
        frac = i / 119.0
        angle = 0.35 * frac  # mild ~20 deg wrist drift over 2.4 s
        drifting.append(
            _make_frame(
                t_ms=i * 20.0,
                jari=[30.0 + frac * 12.0] * 5,
                q=[math.cos(angle / 2.0), 0.0, math.sin(angle / 2.0), 0.0],
                a=[0.0, 0.0, 0.0],
                g=1.0,
            )
        )
    center_drift = find_active_center(drifting, "statis")
    assert abs(center_drift - 60) <= 5, f"Drifting static clip should stay near midpoint 60, got {center_drift}"

    # Case 2: Active pose held frames 0..64 (with mild human tremor), lowered 65..74, dead-still rest 75..119
    active_then_lowered: list[dict] = []
    for i in range(120):
        if i < 65:
            val = 85.0 + 0.4 * math.sin(i * 0.5)
            g = 4.0
        elif i < 75:
            alpha = (i - 65) / 10.0
            val = 85.0 * (1.0 - alpha) + 15.0 * alpha
            g = 90.0
        else:
            val = 15.0
            g = 0.0
        active_then_lowered.append(
            _make_frame(i * 20.0, jari=[val] * 5, q=[1.0, 0.0, 0.0, 0.0], a=[0.0, 0.0, 0.0], g=g)
        )

    center_lower = find_active_center(active_then_lowered, "statis")
    # Must stay centered on the active hold (0..64), NOT slammed onto trailing rest (75..119)
    assert 20 <= center_lower <= 60, f"Active-then-lowered clip slammed onto rest: got {center_lower}"


def test_missing_orientation_and_short_clip_handling() -> None:
    # 30-frame (< 50) clip with q=None, a=None, g=None
    short_frames = [
        {
            "tMs": float(i * 20.0),
            "jari": [10.0 + i * 2.0, 80.0 - i, 50.0, 25.0, 75.0],
            "q": None,
            "a": None,
            "g": None,
        }
        for i in range(30)
    ]

    resampled = resample_clip_to_50hz(short_frames)
    assert len(resampled) == 30
    assert all(f["q"] is None and f["a"] is None for f in resampled)

    center_stat = find_active_center(resampled, "statis")
    center_dyn = find_active_center(resampled, "dinamis")
    assert 0 <= center_stat < 30
    assert 0 <= center_dyn < 30

    clip = {"labelId": "A", "qM": None, "frames": short_frames}
    windows = extract_clip_windows(clip, "statis")
    assert len(windows) == 1
    assert windows[0].shape == (19, 50)
    assert windows[0].dtype == np.float32
    assert np.all(np.isfinite(windows[0]))
    # Missing orientation/accel channels 10..18 should cleanly be zero
    assert float(np.max(np.abs(windows[0][10:19, :]))) == 0.0

    aug = augment_clip_frames(resampled, np.random.default_rng(7))
    assert len(aug) >= 2
    assert all(f["q"] is None and f["a"] is None for f in aug)
    feat_aug = extract_window_19x50(aug, q_m=None, start_idx=0)
    assert feat_aug.shape == (19, 50)
    assert np.all(np.isfinite(feat_aug))

