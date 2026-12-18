"""Tests for SignaNet, streaming calibration/decoder parity, and end-to-end training pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from signa_trainer.calibration import StreamingDecoderSim, tune_streaming_threshold
from signa_trainer.features import FEATURE_SCHEMA_VERSION, TRANSITION_LABEL_ID
from signa_trainer.model import SignaNet
from signa_trainer.train import (
    _extract_streaming_windows,
    _prepare_dataset,
    export_signanet_onnx,
    train_pipeline,
)


def _norm_quat(q: list[float]) -> list[float]:
    n = math.sqrt(sum(c * c for c in q))
    return [c / n for c in q] if n > 1e-8 else [1.0, 0.0, 0.0, 0.0]


def _make_word_clip(
    clip_id: str,
    label_id: str,
    user_id: str,
    session_id: str,
    rng: np.random.Generator,
    user_finger_bias: float = 0.0,
) -> dict:
    """Create a realistic 70-frame (1.4 s) 50 Hz clip for one of three distinct words."""
    n_frames = 70
    frames: list[dict] = []
    phase = float(rng.uniform(-0.2, 0.2))

    for i in range(n_frames):
        t_ms = float(i * 20.0)
        frac = i / max(1, n_frames - 1)
        if label_id == "halo":
            # Dynamic open-hand wave
            wave = math.sin(2.0 * math.pi * (1.5 * frac) + phase)
            angle = 0.45 * wave
            q = _norm_quat([math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0)])
            base_jari = [8.0, 10.0, 10.0, 12.0, 15.0]
            jari = [
                float(np.clip(v + user_finger_bias + 4.0 * wave + rng.normal(0.0, 1.0), 0.0, 100.0))
                for v in base_jari
            ]
            a = [0.65 * math.cos(2.0 * math.pi * 1.5 * frac), 0.15 * wave, 0.05]
            g = abs(140.0 * math.cos(2.0 * math.pi * 1.5 * frac))
        elif label_id == "terima_kasih":
            # Static flat palm tilted forward, fingers mostly closed on thumb/pinky
            angle = 0.65 + float(rng.normal(0.0, 0.02))
            q = _norm_quat([math.cos(angle / 2.0), math.sin(angle / 2.0), 0.0, 0.0])
            base_jari = [85.0, 18.0, 18.0, 82.0, 88.0]
            jari = [
                float(np.clip(v + user_finger_bias + rng.normal(0.0, 1.2), 0.0, 100.0))
                for v in base_jari
            ]
            a = [0.02 * float(rng.normal()), 0.02 * float(rng.normal()), 0.01]
            g = max(0.0, float(rng.normal(4.0, 1.5)))
        else:
            # "tolong": fist-like with index+middle curled high, thumb open, rolled wrist
            angle = -0.75 + float(rng.normal(0.0, 0.02))
            q = _norm_quat([math.cos(angle / 2.0), 0.0, math.sin(angle / 2.0), 0.0])
            base_jari = [12.0, 92.0, 90.0, 88.0, 20.0]
            jari = [
                float(np.clip(v + user_finger_bias + rng.normal(0.0, 1.2), 0.0, 100.0))
                for v in base_jari
            ]
            a = [0.02 * float(rng.normal()), 0.02 * float(rng.normal()), -0.02]
            g = max(0.0, float(rng.normal(5.0, 1.5)))

        frames.append({"tMs": t_ms, "jari": jari, "q": q, "a": a, "g": float(g)})

    return {
        "clipId": clip_id,
        "labelId": label_id,
        "userId": user_id,
        "sessionId": session_id,
        "recordedAt": "2026-01-01T00:00:00Z",
        "qM": [1.0, 0.0, 0.0, 0.0],
        "durationMs": float((n_frames - 1) * 20.0),
        "frames": frames,
        "quality": {
            "hz": 50.0,
            "maxGapMs": 20.0,
            "hasOrientation": True,
            "ok": True,
            "issues": [],
        },
    }


def _make_transition_clip(
    clip_id: str,
    user_id: str,
    session_id: str,
    duration_sec: int,
    rng: np.random.Generator,
    user_finger_bias: float = 0.0,
) -> dict:
    """Create a continuous __TRANSISI__ clip (e.g., 6s or 10s) of relaxed hand rest/drift."""
    n_frames = duration_sec * 50
    frames: list[dict] = []
    for i in range(n_frames):
        t_ms = float(i * 20.0)
        drift = math.sin(i * 0.05) * 6.0
        angle = 0.15 * math.sin(i * 0.03)
        q = _norm_quat([math.cos(angle / 2.0), 0.1 * math.sin(angle / 2.0), 0.0, -0.25])
        base_jari = [48.0, 52.0, 50.0, 49.0, 51.0]
        jari = [
            float(np.clip(v + user_finger_bias + drift + rng.normal(0.0, 1.5), 0.0, 100.0))
            for v in base_jari
        ]
        a = [0.05 * math.sin(i * 0.04), -0.05 * math.cos(i * 0.04), 0.02]
        g = max(0.0, 12.0 + 5.0 * abs(math.cos(i * 0.03)))
        frames.append({"tMs": t_ms, "jari": jari, "q": q, "a": a, "g": float(g)})

    return {
        "clipId": clip_id,
        "labelId": TRANSITION_LABEL_ID,
        "userId": user_id,
        "sessionId": session_id,
        "recordedAt": "2026-01-01T00:00:00Z",
        "qM": [1.0, 0.0, 0.0, 0.0],
        "durationMs": float((n_frames - 1) * 20.0),
        "frames": frames,
        "quality": {
            "hz": 50.0,
            "maxGapMs": 20.0,
            "hasOrientation": True,
            "ok": True,
            "issues": [],
        },
    }


def _build_multi_user_dataset() -> dict:
    rng = np.random.default_rng(7)
    labels = [
        {"id": TRANSITION_LABEL_ID, "nama": "Transisi", "ucapan": "", "kind": "transisi"},
        {"id": "halo", "nama": "Halo", "ucapan": "Halo", "kind": "dinamis"},
        {"id": "terima_kasih", "nama": "Terima Kasih", "ucapan": "Terima kasih", "kind": "statis"},
        {"id": "tolong", "nama": "Tolong", "ucapan": "Tolong", "kind": "statis"},
    ]
    clips: list[dict] = []
    word_ids = ["halo", "terima_kasih", "tolong"]
    users = [("user_a", -2.0), ("user_b", 2.0)]

    clip_counter = 0
    for user_id, bias in users:
        sessions = [f"{user_id}_s1", f"{user_id}_s2"]
        # 12 clips/word per user (6 per session)
        for w in word_ids:
            for k in range(12):
                sess = sessions[k % 2]
                clip_counter += 1
                clips.append(
                    _make_word_clip(
                        clip_id=f"c_{clip_counter}",
                        label_id=w,
                        user_id=user_id,
                        session_id=sess,
                        rng=rng,
                        user_finger_bias=bias,
                    )
                )
        # 2 x 10s __TRANSISI__ clips per user (1 per session)
        for sess in sessions:
            clip_counter += 1
            clips.append(
                _make_transition_clip(
                    clip_id=f"c_{clip_counter}",
                    user_id=user_id,
                    session_id=sess,
                    duration_sec=10,
                    rng=rng,
                    user_finger_bias=bias,
                )
            )

    return {
        "version": 1,
        "featureSchema": FEATURE_SCHEMA_VERSION,
        "labels": labels,
        "clips": clips,
    }


def _build_single_session_dataset() -> dict:
    rng = np.random.default_rng(99)
    labels = [
        {"id": TRANSITION_LABEL_ID, "nama": "Transisi", "ucapan": "", "kind": "transisi"},
        {"id": "halo", "nama": "Halo", "ucapan": "Halo", "kind": "dinamis"},
        {"id": "terima_kasih", "nama": "Terima Kasih", "ucapan": "Terima kasih", "kind": "statis"},
    ]
    clips: list[dict] = []
    idx = 0
    for w in ("halo", "terima_kasih"):
        for _ in range(6):
            idx += 1
            clips.append(_make_word_clip(f"s_{idx}", w, "u1", "sess1", rng))
    for _ in range(2):
        idx += 1
        clips.append(_make_transition_clip(f"s_{idx}", "u1", "sess1", duration_sec=6, rng=rng))

    return {
        "version": 1,
        "featureSchema": FEATURE_SCHEMA_VERSION,
        "labels": labels,
        "clips": clips,
    }


def test_signanet_shape_and_param_budget() -> None:
    model = SignaNet(num_classes=51, in_channels=19)
    x = torch.randn(4, 19, 50, dtype=torch.float32)
    out = model(x)
    assert out.shape == (4, 51)
    assert torch.isfinite(out).all()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 120_000 <= trainable_params <= 400_000, f"Param count {trainable_params} outside [120_000, 400_000]"


def test_streaming_decoder_sim_hysteresis_and_repeat_unlock() -> None:
    # Classes: 0=__TRANSISI__, 1=word1, 2=word2
    dec = StreamingDecoderSim(
        temperature=1.0,
        threshold=0.70,
        ema_alpha=0.55,
        margin=0.18,
        persist_strides=2,
        unlock_prob=0.55,
    )
    strong_w1 = np.array([-4.0, 6.0, -4.0], dtype=np.float32)
    ambiguous = np.array([0.0, 0.2, 0.15], dtype=np.float32)
    strong_trans = np.array([8.0, -4.0, -4.0], dtype=np.float32)

    # 1. Single stride does NOT emit
    assert dec.step(strong_w1) is None

    # 2. Non-consecutive pass-fail-pass resets streak and does NOT emit
    dec.reset()
    assert dec.step(strong_w1) is None  # streak 1
    assert dec.step(ambiguous) is None  # fails margin/threshold -> streak reset to 0
    assert dec.step(strong_w1) is None  # streak 1 again (NOT 2!)

    # 3. 2 consecutive strides above threshold with top1Prob > transProb and margin >= 0.18 emit word 1
    dec.reset()
    assert dec.step(strong_w1) is None
    assert dec.step(strong_w1) == 1

    # 4. Holding word 1 does NOT re-emit
    assert dec.step(strong_w1) is None
    assert dec.step(strong_w1) is None

    # 4b. Non-finite logits guard: safe no-op without poisoning state
    assert dec.step(np.array([float("nan"), 5.0, 0.0], dtype=np.float32)) is None
    assert dec.step(np.array([0.0, float("inf"), 0.0], dtype=np.float32)) is None
    assert dec.step(strong_w1) is None  # still locked on word 1

    # 5. 1 stride of __TRANSISI__ >= 0.55 unlocks repeat of word 1
    assert dec.step(strong_trans) is None
    # After unlock, needs 2 consecutive strides of word 1 to re-emit
    # (With EMA alpha=0.55 after strong_trans, first strong_w1 puts pBar[1] ~0.55 < 0.70,
    # then next two strong_w1 strides exceed 0.70 consecutively and re-emit word 1.)
    emissions = [dec.step(strong_w1) for _ in range(3)]
    assert emissions.count(1) == 1
    assert emissions[0] is None  # never emits on the very first stride after transition


def test_end_to_end_multi_user_grouped_cv_and_onnx_parity(tmp_path: Path) -> None:
    dataset = _build_multi_user_dataset()
    meta = train_pipeline(dataset, tmp_path, epochs=12, seed=42)

    # Eval report checks
    report = meta["evalReport"]
    assert report["splitMode"] == "cross-user"
    assert report["macroF1"] >= 0.85, f"Expected cross-user macroF1 >= 0.85, got {report['macroF1']:.4f}"
    assert len(report["confusionMatrix"]) == 4
    assert all(len(row) == 4 for row in report["confusionMatrix"])
    assert meta["labels"][0]["id"] == TRANSITION_LABEL_ID

    # Meta JSON on disk matches SignaModelMeta schema from app/src/types/ai.ts
    meta_path = tmp_path / "signa-model-meta.json"
    assert meta_path.exists()
    disk_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected_meta_keys = {
        "version",
        "featureSchema",
        "trainedAt",
        "usesOrientation",
        "labels",
        "temperature",
        "threshold",
        "emaAlpha",
        "margin",
        "persistStrides",
        "transitionUnlockProb",
        "evalReport",
    }
    assert expected_meta_keys.issubset(set(disk_meta.keys()))
    assert disk_meta["version"] == 1
    assert disk_meta["featureSchema"] == FEATURE_SCHEMA_VERSION
    assert disk_meta["usesOrientation"] is True

    expected_report_keys = {
        "splitMode",
        "verdict",
        "macroF1",
        "accuracy",
        "ece",
        "streamingTransitionFprPerMin",
        "perClass",
        "confusionMatrix",
        "topConfusions",
        "warnings",
    }
    assert expected_report_keys.issubset(set(disk_meta["evalReport"].keys()))
    assert len(disk_meta["evalReport"]["perClass"]) == 4
    for row in disk_meta["evalReport"]["perClass"]:
        assert {"labelId", "nama", "precision", "recall", "f1", "support"} == set(row.keys())

    # ONNX artifact checks: single self-contained file < 3 MB, loads in ORT
    onnx_path = tmp_path / "signa-model.onnx"
    assert onnx_path.exists()
    assert not (tmp_path / "signa-model.onnx.data").exists()
    assert onnx_path.stat().st_size < 3_000_000

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(123)
    test_batch = rng.normal(0.0, 0.5, size=(4, 19, 50)).astype(np.float32)
    ort_out = sess.run(["logits"], {"features": test_batch})[0]
    assert ort_out.shape == (4, 4)
    assert np.all(np.isfinite(ort_out))

    # Direct PyTorch SignaNet vs ONNX Runtime parity check on random batch (4, 19, 50)
    torch.manual_seed(77)
    ref_model = SignaNet(num_classes=4, in_channels=19).eval()
    ref_onnx = tmp_path / "ref-parity.onnx"
    max_abs_diff = export_signanet_onnx(ref_model, ref_onnx, sample_batch=test_batch)
    assert max_abs_diff < 1e-4, f"ONNX parity max_abs_diff={max_abs_diff}"

    ref_sess = ort.InferenceSession(str(ref_onnx), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_out = ref_model(torch.from_numpy(test_batch)).numpy()
    ref_ort_out = ref_sess.run(["logits"], {"features": test_batch})[0]
    assert float(np.max(np.abs(pt_out - ref_ort_out))) < 1e-4


def test_single_session_fallback_without_crash(tmp_path: Path) -> None:
    dataset = _build_single_session_dataset()
    meta = train_pipeline(dataset, tmp_path, epochs=6, seed=42)

    report = meta["evalReport"]
    assert report["splitMode"] == "single-session"
    assert report["verdict"] == "PERLU_DATA"
    assert len(report["warnings"]) >= 1
    assert any("1 sesi" in w.lower() for w in report["warnings"])


def test_uneven_three_user_subset_preserves_cross_user_split(tmp_path: Path) -> None:
    """3 users where user_c lacks one word class must still stay cross-user (union covers all classes)."""
    rng = np.random.default_rng(31)
    labels = [
        {"id": TRANSITION_LABEL_ID, "nama": "Transisi", "ucapan": "", "kind": "transisi"},
        {"id": "halo", "nama": "Halo", "ucapan": "Halo", "kind": "dinamis"},
        {"id": "terima_kasih", "nama": "Terima Kasih", "ucapan": "Terima kasih", "kind": "statis"},
        {"id": "tolong", "nama": "Tolong", "ucapan": "Tolong", "kind": "statis"},
    ]
    clips: list[dict] = []
    cid = 0
    user_words = [
        ("u1", ["halo", "terima_kasih", "tolong"], -2.0),
        ("u2", ["halo", "tolong"], 0.0),          # missing "terima_kasih"
        ("u3", ["terima_kasih", "tolong"], 2.0),  # missing "halo"
    ]
    for user_id, words, bias in user_words:
        for w in words:
            for _ in range(4):
                cid += 1
                clips.append(_make_word_clip(f"u_{cid}", w, user_id, f"{user_id}_s1", rng, bias))
        cid += 1
        clips.append(_make_transition_clip(f"u_{cid}", user_id, f"{user_id}_s1", 4, rng, bias))

    dataset = {
        "version": 1,
        "featureSchema": FEATURE_SCHEMA_VERSION,
        "labels": labels,
        "clips": clips,
    }
    meta = train_pipeline(dataset, tmp_path, epochs=4, seed=42)
    report = meta["evalReport"]
    assert report["splitMode"] == "cross-user"
    assert all(row["support"] > 0 for row in report["perClass"])


def test_short_50_frame_word_clips_fire_in_streaming_threshold_tuning(tmp_path: Path) -> None:
    """Short 50-frame (1.0 s) word clips must yield enough strides to emit cleanly during threshold tuning."""
    rng = np.random.default_rng(55)
    base_clip = _make_word_clip("short_1", "terima_kasih", "u1", "s1", rng)
    base_clip["frames"] = base_clip["frames"][:50]  # exactly 1.0 s (50 frames)
    base_clip["durationMs"] = 980.0

    dataset = {
        "version": 1,
        "featureSchema": FEATURE_SCHEMA_VERSION,
        "labels": [
            {"id": TRANSITION_LABEL_ID, "nama": "Transisi", "ucapan": "", "kind": "transisi"},
            {"id": "terima_kasih", "nama": "Terima Kasih", "ucapan": "Terima kasih", "kind": "statis"},
        ],
        "clips": [
            base_clip,
            _make_transition_clip("tr_1", "u1", "s1", duration_sec=4, rng=rng),
        ],
    }
    _, prepared, _ = _prepare_dataset(dataset)
    short_word_clip = next(c for c in prepared if c.label_idx == 1)
    windows = _extract_streaming_windows(short_word_clip, stride_frames=5)
    assert windows.shape[1:] == (19, 50)
    assert windows.shape[0] >= 3, f"Expected >= 3 strides for 50-frame word clip, got {windows.shape[0]}"

    # Simulate held-out streams: 4-stride strong word clips + 40-stride transition stream
    strong_w1 = np.tile(np.array([[-4.0, 6.0, -4.0]], dtype=np.float32), (windows.shape[0], 1))
    strong_w2 = np.tile(np.array([[-4.0, -4.0, 6.0]], dtype=np.float32), (windows.shape[0], 1))
    strong_tr = np.tile(np.array([[6.0, -4.0, -4.0]], dtype=np.float32), (40, 1))
    val_streams = [
        (strong_tr, 0),
        (strong_w1, 1),
        (strong_w1, 1),  # consecutive identical word tests cross-clip transition unlock
        (strong_w2, 2),
    ]
    thr, fpr = tune_streaming_threshold(val_streams, temperature=1.0, stride_sec=0.1)
    assert 0.55 <= thr <= 0.92
    assert fpr == 0.0
    # Verify high threshold (> 0.65) is achievable without losing recall on short clips
    assert thr >= 0.65, f"Short word clips should sustain high threshold; got thr={thr}"


def test_duplicate_word_label_ids_deduplicated_and_schema_normalized(tmp_path: Path) -> None:
    """Duplicate word label IDs are deduplicated, __TRANSISI__ kind normalized, invalid IDs/kinds rejected."""
    dataset = _build_single_session_dataset()
    # Inject wrong kind on __TRANSISI__ and duplicate word label IDs (including whitespace)
    dataset["labels"] = [
        {"id": TRANSITION_LABEL_ID, "nama": "Transisi", "ucapan": "", "kind": "statis"},
        {"id": "halo", "nama": "Halo", "ucapan": "Halo", "kind": "dinamis"},
        {"id": " halo ", "nama": "Halo Duplikat", "ucapan": "Halo", "kind": "statis"},
        {"id": "terima_kasih", "nama": "Terima Kasih", "ucapan": "Terima kasih", "kind": "statis"},
    ]

    meta = train_pipeline(dataset, tmp_path, epochs=2, seed=42)
    label_ids = [lbl["id"] for lbl in meta["labels"]]
    assert len(label_ids) == len(set(label_ids)), f"Duplicate label IDs leaked: {label_ids}"
    assert meta["labels"][0]["id"] == TRANSITION_LABEL_ID
    assert meta["labels"][0]["kind"] == "transisi"
    assert all(lbl["kind"] in {"statis", "dinamis", "transisi"} for lbl in meta["labels"])

    # Empty/whitespace label ID must raise ValueError
    bad_empty = {
        **dataset,
        "labels": [
            {"id": TRANSITION_LABEL_ID, "nama": "Transisi", "ucapan": "", "kind": "transisi"},
            {"id": "   ", "nama": "Kosong", "ucapan": "", "kind": "statis"},
        ],
    }
    with pytest.raises(ValueError):
        _prepare_dataset(bad_empty)

    # Invalid kind must raise ValueError
    bad_kind = {
        **dataset,
        "labels": [
            {"id": TRANSITION_LABEL_ID, "nama": "Transisi", "ucapan": "", "kind": "transisi"},
            {"id": "halo", "nama": "Halo", "ucapan": "Halo", "kind": "invalid_kind"},
        ],
    }
    with pytest.raises(ValueError):
        _prepare_dataset(bad_kind)


def test_singleton_class_not_double_counted_in_oof(tmp_path: Path) -> None:
    """When a class has only 1 clip, it must appear in OOF val at most once and emit an advisory warning."""
    rng = np.random.default_rng(71)
    dataset = {
        "version": 1,
        "featureSchema": FEATURE_SCHEMA_VERSION,
        "labels": [
            {"id": TRANSITION_LABEL_ID, "nama": "Transisi", "ucapan": "", "kind": "transisi"},
            {"id": "halo", "nama": "Halo", "ucapan": "Halo", "kind": "dinamis"},
            {"id": "terima_kasih", "nama": "Terima Kasih", "ucapan": "Terima kasih", "kind": "statis"},
        ],
        "clips": [
            _make_transition_clip("tr1", "u1", "s1", duration_sec=4, rng=rng),
            _make_transition_clip("tr2", "u1", "s1", duration_sec=4, rng=rng),
            _make_word_clip("h1", "halo", "u1", "s1", rng),
            _make_word_clip("h2", "halo", "u1", "s1", rng),
            _make_word_clip("t1", "terima_kasih", "u1", "s1", rng),  # singleton class (1 clip)
        ],
    }
    meta = train_pipeline(dataset, tmp_path, epochs=2, seed=42)
    report = meta["evalReport"]
    assert report["splitMode"] == "single-session"
    assert report["verdict"] == "PERLU_DATA"
    tk_row = next(row for row in report["perClass"] if row["labelId"] == "terima_kasih")
    assert tk_row["support"] == 1, f"Singleton class was double-counted in OOF: support={tk_row['support']}"
    assert any("< 2 klip" in w for w in report["warnings"])


