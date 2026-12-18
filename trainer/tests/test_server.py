"""Tests for the Signa HandSense optional local trainer HTTP bridge (127.0.0.1:8765)."""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient

from signa_trainer.features import FEATURE_SCHEMA_VERSION, TRANSITION_LABEL_ID
from signa_trainer.server import create_app


def _norm_quat(q: list[float]) -> list[float]:
    n = math.sqrt(sum(c * c for c in q))
    return [c / n for c in q] if n > 1e-8 else [1.0, 0.0, 0.0, 0.0]


def _make_compact_word_clip(
    clip_id: str,
    label_id: str,
    user_id: str,
    session_id: str,
    rng: np.random.Generator,
) -> dict:
    n_frames = 60
    frames: list[dict] = []
    for i in range(n_frames):
        t_ms = float(i * 20.0)
        frac = i / max(1, n_frames - 1)
        if label_id == "halo":
            wave = math.sin(2.0 * math.pi * frac)
            angle = 0.4 * wave
            q = _norm_quat([math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0)])
            jari = [float(np.clip(10.0 + 4.0 * wave + rng.normal(0.0, 1.0), 0.0, 100.0)) for _ in range(5)]
            a = [0.5 * math.cos(2.0 * math.pi * frac), 0.1 * wave, 0.02]
            g = abs(100.0 * math.cos(2.0 * math.pi * frac))
        else:
            angle = 0.6 + float(rng.normal(0.0, 0.02))
            q = _norm_quat([math.cos(angle / 2.0), math.sin(angle / 2.0), 0.0, 0.0])
            base = [85.0, 18.0, 18.0, 82.0, 88.0]
            jari = [float(np.clip(v + rng.normal(0.0, 1.0), 0.0, 100.0)) for v in base]
            a = [0.02, 0.02, 0.01]
            g = max(0.0, float(rng.normal(4.0, 1.0)))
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


def _make_compact_transition_clip(
    clip_id: str,
    user_id: str,
    session_id: str,
    rng: np.random.Generator,
) -> dict:
    n_frames = 150  # 3s
    frames: list[dict] = []
    for i in range(n_frames):
        t_ms = float(i * 20.0)
        drift = math.sin(i * 0.06) * 5.0
        angle = 0.1 * math.sin(i * 0.04)
        q = _norm_quat([math.cos(angle / 2.0), 0.05, 0.0, -0.2])
        jari = [float(np.clip(50.0 + drift + rng.normal(0.0, 1.2), 0.0, 100.0)) for _ in range(5)]
        a = [0.04 * math.sin(i * 0.04), -0.04 * math.cos(i * 0.04), 0.01]
        g = max(0.0, 10.0 + 4.0 * abs(math.cos(i * 0.03)))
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


def _build_compact_dataset() -> dict:
    rng = np.random.default_rng(1234)
    labels = [
        {"id": TRANSITION_LABEL_ID, "nama": "Transisi", "ucapan": "", "kind": "transisi"},
        {"id": "halo", "nama": "Halo", "ucapan": "Halo", "kind": "dinamis"},
        {"id": "terima_kasih", "nama": "Terima Kasih", "ucapan": "Terima kasih", "kind": "statis"},
    ]
    clips: list[dict] = []
    cid = 0
    for sess in ("s1", "s2"):
        for w in ("halo", "terima_kasih"):
            for _ in range(2):
                cid += 1
                clips.append(_make_compact_word_clip(f"c_{cid}", w, "u1", sess, rng))
        cid += 1
        clips.append(_make_compact_transition_clip(f"c_{cid}", "u1", sess, rng))

    return {
        "version": 1,
        "featureSchema": FEATURE_SCHEMA_VERSION,
        "labels": labels,
        "clips": clips,
    }


def test_health_endpoint_returns_ok(tmp_path: Path) -> None:
    app = create_app(artifacts_root=tmp_path)
    client = TestClient(app)

    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["version"] == 1
    assert body["device"] in {"cpu", "cuda"}

    # Verify CORS header for allowed local origin
    cors_res = client.get("/health", headers={"Origin": "http://127.0.0.1:4174"})
    assert cors_res.status_code == 200
    assert cors_res.headers.get("access-control-allow-origin") == "http://127.0.0.1:4174"


def test_submit_poll_and_download_artifacts(tmp_path: Path) -> None:
    app = create_app(artifacts_root=tmp_path)
    client = TestClient(app)

    dataset = _build_compact_dataset()
    payload = {**dataset, "epochs": 4, "seed": 42}

    post_res = client.post("/jobs", json=payload)
    assert post_res.status_code == 202, post_res.text
    created = post_res.json()
    job_id = created["jobId"]
    assert isinstance(job_id, str) and len(job_id) > 0

    deadline = time.monotonic() + 60.0
    status_body: dict | None = None
    while time.monotonic() < deadline:
        poll_res = client.get(f"/jobs/{job_id}")
        assert poll_res.status_code == 200
        status_body = poll_res.json()
        assert status_body["jobId"] == job_id
        assert status_body["status"] in {"queued", "running", "done", "error"}
        if status_body["status"] in {"done", "error"}:
            break
        time.sleep(0.1)

    assert status_body is not None
    assert status_body["status"] == "done", f"Job did not succeed: {status_body}"
    assert status_body["progressPct"] == 100.0

    meta = status_body.get("meta")
    assert isinstance(meta, dict)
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
    assert expected_meta_keys.issubset(set(meta.keys()))
    assert meta["version"] == 1
    assert meta["featureSchema"] == FEATURE_SCHEMA_VERSION
    assert meta["labels"][0]["id"] == TRANSITION_LABEL_ID

    onnx_res = client.get(f"/jobs/{job_id}/model.onnx")
    assert onnx_res.status_code == 200
    assert onnx_res.headers["content-type"].startswith("application/octet-stream")
    assert len(onnx_res.content) > 0

    # Verify downloaded ONNX bytes load cleanly in ONNX Runtime
    sess = ort.InferenceSession(onnx_res.content, providers=["CPUExecutionProvider"])
    dummy = np.zeros((1, 19, 50), dtype=np.float32)
    out = sess.run(["logits"], {"features": dummy})[0]
    assert out.shape == (1, len(meta["labels"]))

    meta_res = client.get(f"/jobs/{job_id}/meta.json")
    assert meta_res.status_code == 200
    assert meta_res.headers["content-type"].startswith("application/json")
    downloaded_meta = meta_res.json()
    assert downloaded_meta == meta


def test_invalid_dataset_returns_400(tmp_path: Path) -> None:
    app = create_app(artifacts_root=tmp_path)
    client = TestClient(app)
    valid_ds = _build_compact_dataset()

    cases = [
        # Missing labels
        {
            "version": 1,
            "featureSchema": FEATURE_SCHEMA_VERSION,
            "clips": valid_ds["clips"],
        },
        # Empty clips
        {
            "version": 1,
            "featureSchema": FEATURE_SCHEMA_VERSION,
            "labels": valid_ds["labels"],
            "clips": [],
        },
        # Wrong featureSchema
        {
            "version": 1,
            "featureSchema": "signa-wrong-schema-v99",
            "labels": valid_ds["labels"],
            "clips": valid_ds["clips"],
        },
        # Nested payload with invalid dataset
        {
            "dataset": {
                "version": 1,
                "featureSchema": "invalid",
                "labels": [],
                "clips": [],
            },
            "epochs": 4,
        },
    ]

    for bad_payload in cases:
        res = client.post("/jobs", json=bad_payload)
        assert res.status_code == 400, f"Expected 400 for {bad_payload}, got {res.status_code}: {res.text}"
        body = res.json()
        assert isinstance(body.get("detail"), str) and len(body["detail"].strip()) > 0


def test_unknown_job_returns_404(tmp_path: Path) -> None:
    app = create_app(artifacts_root=tmp_path)
    client = TestClient(app)

    assert client.get("/jobs/does-not-exist").status_code == 404
    assert client.get("/jobs/does-not-exist/model.onnx").status_code == 404
    assert client.get("/jobs/does-not-exist/meta.json").status_code == 404

    # Path traversal attempts must never succeed
    for bad_id in ("..%2Fsecret", "bad.id", "bad$id"):
        res = client.get(f"/jobs/{bad_id}")
        assert res.status_code in {400, 404}
        res_onnx = client.get(f"/jobs/{bad_id}/model.onnx")
        assert res_onnx.status_code in {400, 404}


def test_concurrent_job_returns_409(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import signa_trainer.server as server_mod

    started = threading.Event()
    release = threading.Event()

    def _blocking_train_pipeline(
        dataset: dict,
        out_dir: Path,
        progress_cb=None,
        epochs: int = 60,
        seed: int = 42,
    ) -> dict:
        if progress_cb is not None:
            progress_cb({"stage": "cv", "progressPct": 25.0, "message": "Sedang melatih..."})
        started.set()
        release.wait(timeout=10.0)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "signa-model.onnx").write_bytes(b"FAKE_ONNX")
        fake_meta = {
            "version": 1,
            "featureSchema": FEATURE_SCHEMA_VERSION,
            "trainedAt": "2026-01-01T00:00:00Z",
            "usesOrientation": True,
            "labels": dataset["labels"],
            "temperature": 1.0,
            "threshold": 0.72,
            "emaAlpha": 0.55,
            "margin": 0.18,
            "persistStrides": 2,
            "transitionUnlockProb": 0.55,
            "evalReport": {
                "splitMode": "cross-session",
                "verdict": "PERLU_DATA",
                "macroF1": 0.9,
                "accuracy": 0.9,
                "ece": 0.05,
                "streamingTransitionFprPerMin": 0.0,
                "perClass": [],
                "confusionMatrix": [],
                "topConfusions": [],
                "warnings": [],
            },
        }
        (out_dir / "signa-model-meta.json").write_text(json.dumps(fake_meta), encoding="utf-8")
        return fake_meta

    monkeypatch.setattr(server_mod, "train_pipeline", _blocking_train_pipeline)

    app = create_app(artifacts_root=tmp_path)
    client = TestClient(app)
    dataset = _build_compact_dataset()

    try:
        # Submit nested format to also verify nested { dataset, epochs } support
        first = client.post("/jobs", json={"dataset": dataset, "epochs": 2})
        assert first.status_code == 202
        job_id = first.json()["jobId"]

        assert started.wait(timeout=5.0), "Background trainer thread did not start in time"

        # Artifacts must not be downloadable while job is still running
        assert client.get(f"/jobs/{job_id}/model.onnx").status_code == 404
        assert client.get(f"/jobs/{job_id}/meta.json").status_code == 404

        # Second concurrent submission must return 409
        second = client.post("/jobs", json=dataset)
        assert second.status_code == 409
        assert isinstance(second.json().get("detail"), str)
    finally:
        release.set()

    # Wait for first job to finish cleanly and release lock
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st = client.get(f"/jobs/{job_id}").json()
        if st["status"] == "done":
            break
        time.sleep(0.05)
    assert client.get(f"/jobs/{job_id}").json()["status"] == "done"
