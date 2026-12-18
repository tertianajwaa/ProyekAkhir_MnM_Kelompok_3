"""Optional local HTTP trainer bridge (127.0.0.1:8765) for Signa HandSense Stage 2 AI."""

from __future__ import annotations

import argparse
import re
import threading
import uuid
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from signa_trainer.features import FEATURE_SCHEMA_VERSION, TRANSITION_LABEL_ID
from signa_trainer.train import train_pipeline

_JOB_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")
_VALID_KINDS = {"statis", "dinamis", "transisi"}
_ALLOWED_ORIGINS = [
    "http://127.0.0.1:4174",
    "http://localhost:4174",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
]


def _default_artifacts_root() -> Path:
    return Path(__file__).resolve().parents[2] / "artifacts"


def _validate_job_id(job_id: str) -> None:
    if not _JOB_ID_PATTERN.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="ID pekerjaan tidak valid.")


def _parse_int_option(value: Any, name: str, default: int, min_val: int | None = None, max_val: int | None = None) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise HTTPException(status_code=400, detail=f"Parameter '{name}' harus berupa bilangan bulat.")
    if min_val is not None and value < min_val:
        raise HTTPException(status_code=400, detail=f"Parameter '{name}' minimal {min_val}.")
    if max_val is not None and value > max_val:
        raise HTTPException(status_code=400, detail=f"Parameter '{name}' maksimal {max_val}.")
    return value


def _extract_job_request(payload: Any) -> tuple[dict[str, Any], int, int]:
    """Support both top-level SignaDatasetV1 (sent by TrainingPage) and nested { dataset, epochs?, seed? }."""
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Isi permintaan harus berupa objek JSON.")

    if "dataset" in payload:
        dataset = payload.get("dataset")
        if not isinstance(dataset, dict):
            raise HTTPException(status_code=400, detail="Properti 'dataset' harus berupa objek JSON.")
        epochs_raw = payload.get("epochs", dataset.get("epochs"))
        seed_raw = payload.get("seed", dataset.get("seed"))
    else:
        dataset = payload
        epochs_raw = payload.get("epochs")
        seed_raw = payload.get("seed")

    epochs = _parse_int_option(epochs_raw, "epochs", default=60, min_val=1, max_val=500)
    seed = _parse_int_option(seed_raw, "seed", default=42)
    return dataset, epochs, seed


def _validate_dataset_sync(dataset: dict[str, Any]) -> None:
    """Fast synchronous validation before launching a background training thread."""
    schema = dataset.get("featureSchema")
    if schema != FEATURE_SCHEMA_VERSION:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Skema fitur dataset tidak didukung ('{schema}'); "
                f"wajib '{FEATURE_SCHEMA_VERSION}'."
            ),
        )

    raw_labels = dataset.get("labels")
    if not isinstance(raw_labels, list) or len(raw_labels) == 0:
        raise HTTPException(
            status_code=400,
            detail="Dataset wajib memiliki daftar 'labels' yang tidak kosong.",
        )

    label_ids: set[str] = set()
    for idx, lbl in enumerate(raw_labels):
        if not isinstance(lbl, dict):
            raise HTTPException(status_code=400, detail=f"Label pada indeks {idx} harus berupa objek.")
        raw_id = lbl.get("id")
        if not isinstance(raw_id, str) or len(raw_id.strip()) == 0:
            raise HTTPException(status_code=400, detail=f"ID label pada indeks {idx} tidak boleh kosong.")
        clean_id = raw_id.strip()
        if clean_id != TRANSITION_LABEL_ID:
            raw_kind = lbl.get("kind")
            if raw_kind is not None and raw_kind != "" and (not isinstance(raw_kind, str) or raw_kind not in _VALID_KINDS):
                raise HTTPException(
                    status_code=400,
                    detail=f"Jenis isyarat label '{clean_id}' tidak valid: '{raw_kind}'.",
                )
        label_ids.add(clean_id)

    if TRANSITION_LABEL_ID not in label_ids:
        raise HTTPException(
            status_code=400,
            detail=f"Dataset wajib menyertakan label transisi '{TRANSITION_LABEL_ID}'.",
        )
    if len(label_ids) < 2:
        raise HTTPException(
            status_code=400,
            detail="Dataset membutuhkan minimal 2 kelas (termasuk '__TRANSISI__').",
        )

    raw_clips = dataset.get("clips")
    if not isinstance(raw_clips, list) or len(raw_clips) == 0:
        raise HTTPException(
            status_code=400,
            detail="Dataset wajib memiliki daftar 'clips' yang tidak kosong.",
        )

    active_label_ids: set[str] = set()
    for clip in raw_clips:
        if not isinstance(clip, dict):
            continue
        quality = clip.get("quality")
        if isinstance(quality, dict) and quality.get("ok") is False:
            continue
        raw_lbl_id = clip.get("labelId")
        if not isinstance(raw_lbl_id, str):
            continue
        clean_lbl_id = raw_lbl_id.strip()
        if clean_lbl_id not in label_ids:
            continue
        frames = clip.get("frames")
        if isinstance(frames, list) and len(frames) > 0:
            active_label_ids.add(clean_lbl_id)

    if TRANSITION_LABEL_ID not in active_label_ids:
        raise HTTPException(
            status_code=400,
            detail=f"Tidak ditemukan klip valid untuk kelas '{TRANSITION_LABEL_ID}'.",
        )
    if len(active_label_ids) < 2:
        raise HTTPException(
            status_code=400,
            detail="Dataset membutuhkan minimal 2 kelas dengan klip rekaman valid (termasuk '__TRANSISI__').",
        )


def create_app(artifacts_root: Path | None = None) -> FastAPI:
    """Create the FastAPI local trainer service app."""
    root_dir = Path(artifacts_root) if artifacts_root is not None else _default_artifacts_root()

    api = FastAPI(
        title="Signa HandSense Local Trainer Bridge",
        version="1.0.0",
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=_ALLOWED_ORIGINS,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    state_lock = threading.Lock()
    jobs: dict[str, dict[str, Any]] = {}
    active_job_id: str | None = None

    def _safe_job_dir(job_id: str) -> Path:
        _validate_job_id(job_id)
        resolved_root = root_dir.resolve()
        candidate = (resolved_root / job_id).resolve()
        if not candidate.is_relative_to(resolved_root):
            raise HTTPException(status_code=400, detail="ID pekerjaan tidak valid.")
        return candidate

    def _serialize_job(job: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "jobId": job["jobId"],
            "status": job["status"],
            "stage": job["stage"],
            "progressPct": job["progressPct"],
            "message": job["message"],
        }
        if job.get("meta") is not None:
            payload["meta"] = job["meta"]
        if job.get("error") is not None:
            payload["error"] = job["error"]
        return payload

    def _run_training_job(
        job_id: str,
        dataset: dict[str, Any],
        job_dir: Path,
        epochs: int,
        seed: int,
    ) -> None:
        nonlocal active_job_id

        def _on_progress(info: dict[str, Any]) -> None:
            with state_lock:
                job = jobs.get(job_id)
                if job is None:
                    return
                stage = str(info.get("stage") or job["stage"])
                pct = float(info.get("progressPct", job["progressPct"]))
                msg = str(info.get("message") or job["message"])
                job["status"] = "running"
                job["stage"] = stage
                job["progressPct"] = min(99.0, pct) if stage == "done" else pct
                job["message"] = msg

        try:
            with state_lock:
                if job_id in jobs:
                    jobs[job_id]["status"] = "running"
                    jobs[job_id]["stage"] = "prepare"
                    jobs[job_id]["progressPct"] = 2.0
                    jobs[job_id]["message"] = "Memulai pelatihan model AI..."

            meta = train_pipeline(
                dataset=dataset,
                out_dir=job_dir,
                progress_cb=_on_progress,
                epochs=epochs,
                seed=seed,
            )

            with state_lock:
                if job_id in jobs:
                    jobs[job_id]["status"] = "done"
                    jobs[job_id]["stage"] = "done"
                    jobs[job_id]["progressPct"] = 100.0
                    jobs[job_id]["message"] = "Pelatihan selesai dan model siap digunakan."
                    jobs[job_id]["meta"] = meta
                    jobs[job_id]["error"] = None
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc).strip() or "Pelatihan model gagal karena kesalahan internal."
            with state_lock:
                if job_id in jobs:
                    jobs[job_id]["status"] = "error"
                    jobs[job_id]["stage"] = "error"
                    jobs[job_id]["message"] = err_msg
                    jobs[job_id]["error"] = err_msg
        finally:
            with state_lock:
                if active_job_id == job_id:
                    active_job_id = None

    @api.get("/health")
    def get_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": 1,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        }

    @api.post("/jobs", status_code=202)
    async def create_job(request: Request) -> JSONResponse:
        nonlocal active_job_id

        try:
            raw_payload = await request.json()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=400,
                detail="Format JSON permintaan tidak valid atau rusak.",
            ) from exc

        dataset, epochs, seed = _extract_job_request(raw_payload)
        _validate_dataset_sync(dataset)

        with state_lock:
            if active_job_id is not None:
                raise HTTPException(
                    status_code=409,
                    detail="Pelatihan lain sedang berjalan. Tunggu hingga selesai sebelum memulai pekerjaan baru.",
                )
            job_id = f"job_{uuid.uuid4().hex[:12]}"
            job_dir = _safe_job_dir(job_id)
            jobs[job_id] = {
                "jobId": job_id,
                "status": "queued",
                "stage": "queued",
                "progressPct": 0.0,
                "message": "Pekerjaan pelatihan diterima dan masuk antrean.",
                "meta": None,
                "error": None,
                "dir": job_dir,
            }
            active_job_id = job_id

        try:
            worker = threading.Thread(
                target=_run_training_job,
                args=(job_id, dataset, job_dir, epochs, seed),
                name=f"signa-trainer-{job_id}",
                daemon=True,
            )
            worker.start()
        except Exception as exc:  # noqa: BLE001
            with state_lock:
                if active_job_id == job_id:
                    active_job_id = None
                if job_id in jobs:
                    jobs[job_id]["status"] = "error"
                    jobs[job_id]["error"] = str(exc)
            raise HTTPException(
                status_code=500,
                detail="Gagal memulai utas latar belakang untuk pelatihan.",
            ) from exc

        return JSONResponse(status_code=202, content={"jobId": job_id})

    @api.get("/jobs/{job_id}")
    def get_job_status(job_id: str) -> dict[str, Any]:
        _validate_job_id(job_id)
        with state_lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Pekerjaan pelatihan tidak ditemukan.")
            return _serialize_job(job)

    def _resolve_artifact_file(job_id: str, filename: str) -> Path:
        job_dir = _safe_job_dir(job_id)
        with state_lock:
            job = jobs.get(job_id)
            if job is None or job.get("status") != "done":
                raise HTTPException(
                    status_code=404,
                    detail="Artefak model belum tersedia atau pekerjaan tidak ditemukan.",
                )
        artifact_path = (job_dir / filename).resolve()
        if not artifact_path.is_relative_to(job_dir.resolve()) or not artifact_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Berkas artefak '{filename}' tidak ditemukan.",
            )
        return artifact_path

    @api.get("/jobs/{job_id}/model.onnx")
    def download_model_onnx(job_id: str) -> FileResponse:
        onnx_path = _resolve_artifact_file(job_id, "signa-model.onnx")
        return FileResponse(
            path=onnx_path,
            media_type="application/octet-stream",
            filename="signa-model.onnx",
        )

    @api.get("/jobs/{job_id}/meta.json")
    def download_model_meta(job_id: str) -> FileResponse:
        meta_path = _resolve_artifact_file(job_id, "signa-model-meta.json")
        return FileResponse(
            path=meta_path,
            media_type="application/json",
            filename="signa-model-meta.json",
        )

    return api


app = create_app()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="signa-trainer-server",
        description="Run the optional local Signa HandSense AI trainer HTTP bridge.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    args = parser.parse_args(argv)
    uvicorn.run("signa_trainer.server:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
