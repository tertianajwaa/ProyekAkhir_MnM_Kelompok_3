"""End-to-end Stage 2 SignaNet training, grouped CV, calibration, and ONNX export."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnx
import onnxruntime as ort
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from signa_trainer.augment import (
    augment_clip_frames,
    augment_tensor_19x50,
    make_synthetic_transition,
)
from signa_trainer.calibration import (
    DEFAULT_EMA_ALPHA,
    DEFAULT_MARGIN,
    DEFAULT_PERSIST_STRIDES,
    DEFAULT_UNLOCK_PROB,
    build_quality_verdict,
    fit_temperature,
    tune_streaming_threshold,
)
from signa_trainer.features import (
    FEATURE_CHANNELS,
    FEATURE_SCHEMA_VERSION,
    TRANSITION_LABEL_ID,
    WINDOW_FRAMES,
    extract_window_19x50,
    find_active_center,
    resample_clip_to_50hz,
)
from signa_trainer.model import SignaNet


@dataclass
class _PreparedClip:
    clip_id: str
    label_idx: int
    label_id: str
    kind: str
    user_id: str
    session_id: str
    q_m: list[float] | None
    frames_50hz: list[dict]
    has_orientation: bool


_VALID_KINDS = {"statis", "dinamis", "transisi"}


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _extract_windows_from_50hz(
    frames_50hz: list[dict],
    q_m: list[float] | None,
    kind: str,
    label_id: str,
    jitter_frames: int = 0,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """Extract one or more [19, 50] windows from already-resampled 50 Hz frames."""
    n = len(frames_50hz)
    if n == 0:
        return []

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


def _extract_streaming_windows(
    clip: _PreparedClip,
    stride_frames: int = 5,
    min_word_strides: int = DEFAULT_PERSIST_STRIDES + 2,
) -> np.ndarray:
    """Extract overlapping [N_strides, 19, 50] windows at 100 ms (5-frame) stride.

    Short word clips (<= ~1.2 s) are padded to at least `min_word_strides` evenly spaced starts
    so EMA warmup + `persist_strides` hysteresis can fire cleanly during threshold calibration.
    """
    n = len(clip.frames_50hz)
    max_start = max(0, n - WINDOW_FRAMES)
    if n <= WINDOW_FRAMES:
        starts = [0]
    else:
        starts = list(range(0, max_start + 1, stride_frames))

    if clip.label_idx > 0 and len(starts) < min_word_strides:
        if max_start == 0:
            starts = [0] * min_word_strides
        else:
            starts = [
                int(round(pos))
                for pos in np.linspace(0, max_start, num=min_word_strides)
            ]

    windows = [extract_window_19x50(clip.frames_50hz, clip.q_m, start_idx=s) for s in starts]
    return np.stack(windows, axis=0).astype(np.float32)


def _prepare_dataset(dataset: dict) -> tuple[list[dict], list[_PreparedClip], bool]:
    """Validate dataset schema, deduplicate labels, normalize __TRANSISI__ at index 0, and resample."""
    schema = dataset.get("featureSchema")
    if schema != FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported featureSchema '{schema}'; expected '{FEATURE_SCHEMA_VERSION}'."
        )

    raw_labels = list(dataset.get("labels") or [])
    if not raw_labels:
        raise ValueError("Dataset must contain at least 2 labels including __TRANSISI__.")

    deduped_labels: list[dict] = []
    seen_ids: set[str] = set()
    for idx, lbl in enumerate(raw_labels):
        if not isinstance(lbl, dict):
            raise ValueError(f"Label at index {idx} must be an object.")
        raw_id = lbl.get("id")
        if not isinstance(raw_id, str) or len(raw_id.strip()) == 0:
            raise ValueError(f"Label at index {idx} has an empty or invalid 'id'.")
        clean_id = raw_id.strip()
        if clean_id in seen_ids:
            continue
        seen_ids.add(clean_id)

        if clean_id == TRANSITION_LABEL_ID:
            clean_kind = "transisi"
        else:
            raw_kind = lbl.get("kind")
            if raw_kind is None or raw_kind == "":
                clean_kind = "statis"
            elif isinstance(raw_kind, str) and raw_kind in _VALID_KINDS:
                clean_kind = raw_kind
            else:
                raise ValueError(
                    f"Label '{clean_id}' has invalid kind '{raw_kind}'; expected one of {sorted(_VALID_KINDS)}."
                )

        deduped_labels.append(
            {
                "id": clean_id,
                "nama": str(lbl.get("nama") if lbl.get("nama") is not None else clean_id),
                "ucapan": str(lbl.get("ucapan") if lbl.get("ucapan") is not None else ""),
                "kind": clean_kind,
            }
        )

    trans_labels = [lbl for lbl in deduped_labels if lbl["id"] == TRANSITION_LABEL_ID]
    if not trans_labels:
        raise ValueError(f"Dataset must include transition label '{TRANSITION_LABEL_ID}'.")

    word_labels = [lbl for lbl in deduped_labels if lbl["id"] != TRANSITION_LABEL_ID]
    ordered_labels = [trans_labels[0], *word_labels]

    label_by_id = {lbl["id"]: lbl for lbl in ordered_labels}
    valid_clips_raw: list[tuple[dict, str]] = []
    for clip in dataset.get("clips") or []:
        quality = clip.get("quality")
        if isinstance(quality, dict) and quality.get("ok") is False:
            continue
        raw_lbl_id = clip.get("labelId")
        if not isinstance(raw_lbl_id, str):
            continue
        lbl_id = raw_lbl_id.strip()
        if lbl_id not in label_by_id:
            continue
        frames = clip.get("frames") or []
        if not frames:
            continue
        valid_clips_raw.append((clip, lbl_id))

    present_ids = {lbl_id for _, lbl_id in valid_clips_raw}
    if TRANSITION_LABEL_ID not in present_ids:
        raise ValueError(f"No valid clips found for '{TRANSITION_LABEL_ID}'.")

    active_labels = [lbl for lbl in ordered_labels if lbl["id"] in present_ids]

    if len(active_labels) < 2:
        raise ValueError("Dataset requires at least 2 classes with valid clips (including __TRANSISI__).")

    id_to_idx = {lbl["id"]: idx for idx, lbl in enumerate(active_labels)}
    prepared: list[_PreparedClip] = []
    orient_count = 0

    for idx, (clip, lbl_id) in enumerate(valid_clips_raw):
        lbl_idx = id_to_idx[lbl_id]
        kind = active_labels[lbl_idx]["kind"]
        frames_50hz = resample_clip_to_50hz(clip["frames"])
        if not frames_50hz:
            continue

        quality = clip.get("quality") or {}
        if "hasOrientation" in quality:
            has_orient = bool(quality["hasOrientation"])
        else:
            has_orient = any(f.get("q") is not None for f in frames_50hz)
        if has_orient:
            orient_count += 1

        q_m_raw = clip.get("qM")
        q_m = [float(v) for v in q_m_raw] if q_m_raw is not None else None

        prepared.append(
            _PreparedClip(
                clip_id=str(clip.get("clipId") or f"clip_{idx}"),
                label_idx=lbl_idx,
                label_id=lbl_id,
                kind=kind,
                user_id=str(clip.get("userId") or "default_user"),
                session_id=str(clip.get("sessionId") or "default_session"),
                q_m=q_m,
                frames_50hz=frames_50hz,
                has_orientation=has_orient,
            )
        )

    uses_orientation = (orient_count / max(1, len(prepared))) >= 0.90
    return active_labels, prepared, uses_orientation


def _try_group_splits(
    y: np.ndarray,
    groups: np.ndarray,
    num_classes: int,
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Return valid group-isolated folds where every fold's train and the OOF union cover all classes."""
    unique_groups = sorted(set(groups.tolist()))
    n_groups = len(unique_groups)
    if n_groups < 2:
        return None

    all_classes = set(range(num_classes))

    if n_groups == 2:
        folds: list[tuple[np.ndarray, np.ndarray]] = []
        for g in unique_groups:
            val_idx = np.where(groups == g)[0]
            train_idx = np.where(groups != g)[0]
            if len(train_idx) == 0 or len(val_idx) == 0:
                return None
            if set(y[train_idx].tolist()) != all_classes or set(y[val_idx].tolist()) != all_classes:
                return None
            folds.append((train_idx, val_idx))
        return folds

    max_splits = min(5, n_groups)
    for n_splits in range(max_splits, 1, -1):
        try:
            sgkf = StratifiedGroupKFold(n_splits=n_splits)
            candidate_folds = list(sgkf.split(np.zeros(len(y)), y, groups))
        except ValueError:
            continue
        valid = True
        oof_val_classes: set[int] = set()
        for train_idx, val_idx in candidate_folds:
            if len(train_idx) == 0 or len(val_idx) == 0:
                valid = False
                break
            if set(y[train_idx].tolist()) != all_classes:
                valid = False
                break
            oof_val_classes.update(y[val_idx].tolist())
        if valid and oof_val_classes == all_classes:
            return candidate_folds

    return None


def _build_cv_splits(
    clips: list[_PreparedClip],
    num_classes: int,
    seed: int,
) -> tuple[str, list[tuple[np.ndarray, np.ndarray]], list[str]]:
    """Select honest evaluation split mode: cross-user -> cross-session -> single-session."""
    y = np.array([c.label_idx for c in clips], dtype=np.int64)
    users = np.array([c.user_id for c in clips], dtype=object)
    sessions = np.array([f"{c.user_id}::{c.session_id}" for c in clips], dtype=object)

    user_folds = _try_group_splits(y, users, num_classes)
    if user_folds is not None:
        return ("cross-user", user_folds, [])

    session_folds = _try_group_splits(y, sessions, num_classes)
    if session_folds is not None:
        return ("cross-session", session_folds, [])

    # Single-session fallback: clip-level StratifiedKFold without crashing
    class_counts = [int(np.sum(y == c)) for c in range(num_classes)]
    min_count = min(class_counts)
    if min_count >= 2:
        n_splits = min(3, min_count)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return ("single-session", list(skf.split(np.zeros(len(y)), y)), [])

    # Ultra-sparse fallback (at least one class has only 1 clip):
    rng = np.random.default_rng(seed)
    fold_tr: list[list[int]] = [[], []]
    fold_va: list[list[int]] = [[], []]
    for c in range(num_classes):
        idxs = np.where(y == c)[0]
        if len(idxs) == 1:
            idx0 = int(idxs[0])
            fold_tr[0].append(idx0)
            fold_tr[1].append(idx0)
            fold_va[0].append(idx0)
        else:
            perm = rng.permutation(idxs)
            mid = len(perm) // 2
            a, b = perm[:mid].tolist(), perm[mid:].tolist()
            fold_tr[0].extend(a)
            fold_va[0].extend(b)
            fold_tr[1].extend(b)
            fold_va[1].extend(a)

    folds: list[tuple[np.ndarray, np.ndarray]] = [
        (np.array(fold_tr[0], dtype=np.int64), np.array(fold_va[0], dtype=np.int64))
    ]
    if len(fold_va[1]) > 0:
        folds.append((np.array(fold_tr[1], dtype=np.int64), np.array(fold_va[1], dtype=np.int64)))

    singleton_warning = (
        "Minimal satu kelas hanya memiliki < 2 klip — metrik validasi kelas tersebut belum terpisah penuh; "
        "tambahkan rekaman klip baru."
    )
    return ("single-session", folds, [singleton_warning])


def _build_epoch_train_tensors(
    train_clips: list[_PreparedClip],
    rng: np.random.Generator,
    word_copies: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one epoch of on-the-fly augmented windows + synthetic active-core transitions."""
    xs: list[np.ndarray] = []
    ys: list[int] = []

    word_clips = [c for c in train_clips if c.label_idx > 0]

    for clip in train_clips:
        if clip.label_idx == 0:
            use_frame_aug = float(rng.random()) < 0.65
            frames = augment_clip_frames(clip.frames_50hz, rng) if use_frame_aug else clip.frames_50hz
            windows = _extract_windows_from_50hz(
                frames, clip.q_m, clip.kind, clip.label_id, jitter_frames=10, rng=rng
            )
            for w in windows:
                if float(rng.random()) < 0.65:
                    w = augment_tensor_19x50(w, rng)
                xs.append(w)
                ys.append(0)
        else:
            for copy_idx in range(word_copies):
                use_frame_aug = (copy_idx > 0) or (float(rng.random()) < 0.60)
                frames = augment_clip_frames(clip.frames_50hz, rng) if use_frame_aug else clip.frames_50hz
                jitter = 6 if use_frame_aug else 3
                windows = _extract_windows_from_50hz(
                    frames, clip.q_m, clip.kind, clip.label_id, jitter_frames=jitter, rng=rng
                )
                for w in windows:
                    if float(rng.random()) < 0.70:
                        w = augment_tensor_19x50(w, rng)
                    xs.append(w)
                    ys.append(clip.label_idx)

    # Synthetic active-core transitions between distinct word classes
    distinct_word_classes = sorted({c.label_idx for c in word_clips})
    if len(distinct_word_classes) >= 2:
        by_class: dict[int, list[_PreparedClip]] = {c: [] for c in distinct_word_classes}
        for c in word_clips:
            by_class[c.label_idx].append(c)

        n_synth = max(4, min(len(word_clips) // 2, 24))
        for _ in range(n_synth):
            c_a, c_b = rng.choice(distinct_word_classes, size=2, replace=False)
            clip_a = by_class[int(c_a)][int(rng.integers(0, len(by_class[int(c_a)])))]
            clip_b = by_class[int(c_b)][int(rng.integers(0, len(by_class[int(c_b)])))]
            spliced = make_synthetic_transition(
                clip_a.frames_50hz,
                clip_a.kind,
                clip_b.frames_50hz,
                clip_b.kind,
                rng,
            )
            if spliced:
                w = extract_window_19x50(spliced, clip_a.q_m, start_idx=0)
                w = augment_tensor_19x50(w, rng)
                xs.append(w)
                ys.append(0)

    x_arr = np.stack(xs, axis=0).astype(np.float32)
    y_arr = np.array(ys, dtype=np.int64)
    return x_arr, y_arr


def _build_val_windows(val_clips: list[_PreparedClip]) -> tuple[np.ndarray, np.ndarray]:
    """Extract strictly unaugmented centered windows from held-out validation clips."""
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for clip in val_clips:
        windows = _extract_windows_from_50hz(
            clip.frames_50hz,
            clip.q_m,
            clip.kind,
            clip.label_id,
            jitter_frames=0,
            rng=None,
        )
        for w in windows:
            xs.append(w)
            ys.append(clip.label_idx)
    return np.stack(xs, axis=0).astype(np.float32), np.array(ys, dtype=np.int64)


def _compute_inv_sqrt_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    weights = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0)
    nonzero = weights[weights > 0]
    if len(nonzero) > 0:
        weights = weights / float(np.mean(nonzero))
    return torch.tensor(weights, dtype=torch.float32)


def _predict_logits(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    outs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[start : start + batch_size]).to(device)
            logits = model(xb).cpu().numpy()
            outs.append(logits)
    return np.concatenate(outs, axis=0).astype(np.float32)


def _train_single_model(
    train_clips: list[_PreparedClip],
    num_classes: int,
    epochs: int,
    seed: int,
    device: torch.device,
    val_data: tuple[np.ndarray, np.ndarray] | None = None,
    patience: int = 12,
) -> tuple[SignaNet, int, np.ndarray | None]:
    """Train one SignaNet model; optionally early-stop on val Macro F1."""
    _seed_everything(seed)
    rng = np.random.default_rng(seed)

    model = SignaNet(num_classes=num_classes, in_channels=FEATURE_CHANNELS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    word_copies = 2 if len(train_clips) <= 120 else 1
    batch_size = min(32, max(8, len(train_clips)))

    best_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = epochs
    best_state = copy.deepcopy(model.state_dict())
    best_val_logits: np.ndarray | None = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        x_tr, y_tr = _build_epoch_train_tensors(train_clips, rng, word_copies=word_copies)
        class_weights = _compute_inv_sqrt_weights(y_tr, num_classes).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

        ds = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr))
        drop_last = len(ds) > batch_size and (len(ds) % batch_size == 1)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=drop_last)

        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        scheduler.step()

        if val_data is not None:
            x_va, y_va = val_data
            val_logits = _predict_logits(model, x_va, device)
            val_preds = np.argmax(val_logits, axis=1)
            val_present_labels = sorted(set(y_va.tolist()))
            val_f1 = float(
                f1_score(y_va, val_preds, labels=val_present_labels, average="macro", zero_division=0)
            )
            with torch.no_grad():
                val_loss = float(
                    nn.functional.cross_entropy(
                        torch.from_numpy(val_logits), torch.from_numpy(y_va)
                    ).item()
                )

            improved = (val_f1 > best_f1 + 1e-6) or (
                abs(val_f1 - best_f1) <= 1e-6 and val_loss < best_val_loss - 1e-6
            )
            if improved:
                best_f1 = val_f1
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                best_val_logits = val_logits
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    if val_data is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best_val_logits


def export_signanet_onnx(
    model: SignaNet,
    onnx_path: Path,
    sample_batch: np.ndarray | None = None,
) -> float:
    """Export SignaNet to a single self-contained ONNX file and verify numerical parity vs PyTorch."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path = Path(f"{onnx_path}.data")
    if sidecar_path.exists():
        sidecar_path.unlink()

    cpu_model = copy.deepcopy(model).to(torch.device("cpu")).eval()
    dummy = torch.zeros((1, FEATURE_CHANNELS, WINDOW_FRAMES), dtype=torch.float32)

    # Export with standard ONNX ops and dynamic batch dimension
    torch.onnx.export(
        cpu_model,
        (dummy,),
        str(onnx_path),
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
        do_constant_folding=True,
        dynamo=False,
    )

    # guarantee single self-contained onnx file
    proto = onnx.load(str(onnx_path), load_external_data=True)
    onnx.save_model(proto, str(onnx_path), save_as_external_data=False)
    if sidecar_path.exists():
        sidecar_path.unlink()

    # Verify numerical parity on a multi-item batch (4, 19, 50)
    if sample_batch is None:
        rng = np.random.default_rng(2026)
        test_x = rng.normal(0.0, 0.5, size=(4, FEATURE_CHANNELS, WINDOW_FRAMES)).astype(np.float32)
    else:
        test_x = np.asarray(sample_batch, dtype=np.float32)

    with torch.no_grad():
        pt_out = cpu_model(torch.from_numpy(test_x)).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"features": test_x})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    if not math.isfinite(max_abs_diff) or max_abs_diff >= 1e-4:
        raise RuntimeError(f"ONNX numerical parity check failed: max_abs_diff={max_abs_diff}")
    return max_abs_diff


def train_pipeline(
    dataset: dict,
    out_dir: Path,
    progress_cb: Callable[[dict], None] | None = None,
    epochs: int = 60,
    seed: int = 42,
) -> dict:
    """Run grouped CV, temperature/threshold calibration, full refit, and ONNX + meta export."""
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _emit(stage: str, pct: float, message: str) -> None:
        if progress_cb is not None:
            progress_cb({"stage": stage, "progressPct": round(pct, 1), "message": message})

    _emit("prepare", 5.0, "Memvalidasi dataset dan meresample sinyal ke 50 Hz...")
    labels, clips, uses_orientation = _prepare_dataset(dataset)
    num_classes = len(labels)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_mode, folds, split_warnings = _build_cv_splits(clips, num_classes, seed=seed)
    n_folds = len(folds)
    _emit("cv", 10.0, f"Memulai validasi silang ({split_mode}, {n_folds} fold)...")

    oof_logits_list: list[np.ndarray] = []
    oof_targets_list: list[np.ndarray] = []
    val_streams: list[tuple[np.ndarray, int]] = []
    best_epochs: list[int] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        train_clips = [clips[int(i)] for i in tr_idx]
        val_clips = [clips[int(i)] for i in va_idx]
        x_va, y_va = _build_val_windows(val_clips)

        fold_model, best_ep, best_val_logits = _train_single_model(
            train_clips=train_clips,
            num_classes=num_classes,
            epochs=epochs,
            seed=seed + fold_idx * 101,
            device=device,
            val_data=(x_va, y_va),
            patience=12,
        )
        best_epochs.append(best_ep)
        if best_val_logits is None:
            best_val_logits = _predict_logits(fold_model, x_va, device)

        oof_logits_list.append(best_val_logits)
        oof_targets_list.append(y_va)

        # build held-out 100 ms
        for clip in val_clips:
            stream_windows = _extract_streaming_windows(clip, stride_frames=5)
            stream_logits = _predict_logits(fold_model, stream_windows, device)
            val_streams.append((stream_logits, clip.label_idx))

        pct = 10.0 + 55.0 * ((fold_idx + 1) / max(1, n_folds))
        _emit("cv", pct, f"Selesai fold {fold_idx + 1}/{n_folds} (epoch terbaik: {best_ep}).")

    oof_logits = np.concatenate(oof_logits_list, axis=0)
    oof_targets = np.concatenate(oof_targets_list, axis=0)
    oof_preds = np.argmax(oof_logits, axis=1)

    _emit("calibration", 70.0, "Menghitung metrik OOF, kalibrasi suhu, dan ambang streaming...")
    class_indices = list(range(num_classes))
    prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        oof_targets, oof_preds, labels=class_indices, zero_division=0
    )
    macro_f1 = float(np.mean(f1_arr))
    accuracy = float(np.mean(oof_preds == oof_targets)) if len(oof_targets) > 0 else 0.0

    cm = confusion_matrix(oof_targets, oof_preds, labels=class_indices)
    cm_list = [[int(v) for v in row] for row in cm.tolist()]

    per_class: list[dict[str, Any]] = []
    for idx, lbl in enumerate(labels):
        per_class.append(
            {
                "labelId": lbl["id"],
                "nama": lbl["nama"],
                "precision": round(float(prec_arr[idx]), 4),
                "recall": round(float(rec_arr[idx]), 4),
                "f1": round(float(f1_arr[idx]), 4),
                "support": int(sup_arr[idx]),
            }
        )

    confused_pairs: list[dict[str, Any]] = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm_list[i][j] > 0:
                confused_pairs.append(
                    {
                        "actualId": labels[i]["id"],
                        "actualNama": labels[i]["nama"],
                        "predictedId": labels[j]["id"],
                        "predictedNama": labels[j]["nama"],
                        "count": cm_list[i][j],
                    }
                )
    confused_pairs.sort(key=lambda item: item["count"], reverse=True)
    top_confusions = confused_pairs[:5]

    temperature, ece = fit_temperature(oof_logits, oof_targets)
    threshold, fpr_per_min = tune_streaming_threshold(val_streams, temperature=temperature, stride_sec=0.1)
    verdict, warnings = build_quality_verdict(
        split_mode=split_mode,
        macro_f1=macro_f1,
        per_class_metrics=per_class,
        fpr_per_min=fpr_per_min,
    )
    for w in split_warnings:
        if w not in warnings:
            warnings.append(w)

    refit_epochs = min(epochs, max(4, int(round(float(np.median(best_epochs))))))
    _emit("refit", 80.0, f"Melatih model akhir pada 100% data ({refit_epochs} epoch)...")
    final_model, _, _ = _train_single_model(
        train_clips=clips,
        num_classes=num_classes,
        epochs=refit_epochs,
        seed=seed + 999,
        device=device,
        val_data=None,
    )

    _emit("export", 92.0, "Mengekspor model ONNX dan memverifikasi paritas numerik...")
    onnx_path = out_dir / "signa-model.onnx"
    export_signanet_onnx(final_model, onnx_path)

    qm_list = [c.q_m for c in clips if c.q_m is not None and len(c.q_m) == 4]
    reference_qm: list[float] | None = None
    if qm_list:
        first_q = np.array(qm_list[0], dtype=np.float64)
        first_n = float(np.linalg.norm(first_q))
        if first_n > 1e-8:
            first_q = first_q / first_n
            acc_q = np.zeros(4, dtype=np.float64)
            for q in qm_list:
                qv = np.array(q, dtype=np.float64)
                qn = float(np.linalg.norm(qv))
                if qn <= 1e-8:
                    continue
                qv = qv / qn
                if float(np.dot(qv, first_q)) < 0.0:
                    qv = -qv
                acc_q += qv
            acc_n = float(np.linalg.norm(acc_q))
            if acc_n > 1e-8:
                acc_q = acc_q / acc_n
                reference_qm = [round(float(v), 6) for v in acc_q.tolist()]

    meta: dict[str, Any] = {
        "version": 1,
        "featureSchema": FEATURE_SCHEMA_VERSION,
        "trainedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "usesOrientation": bool(uses_orientation),
        "referenceQM": reference_qm,
        "labels": labels,
        "temperature": round(float(temperature), 4),
        "threshold": round(float(threshold), 4),
        "emaAlpha": DEFAULT_EMA_ALPHA,
        "margin": DEFAULT_MARGIN,
        "persistStrides": DEFAULT_PERSIST_STRIDES,
        "transitionUnlockProb": DEFAULT_UNLOCK_PROB,
        "evalReport": {
            "splitMode": split_mode,
            "verdict": verdict,
            "macroF1": round(macro_f1, 4),
            "accuracy": round(accuracy, 4),
            "ece": round(float(ece), 4),
            "streamingTransitionFprPerMin": round(float(fpr_per_min), 4),
            "perClass": per_class,
            "confusionMatrix": cm_list,
            "topConfusions": top_confusions,
            "warnings": warnings,
        },
    }

    meta_path = out_dir / "signa-model-meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    _emit("done", 100.0, "Pelatihan selesai dan model siap digunakan.")
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="signa-train",
        description="Train Signa HandSense Stage 2 AI model and export ONNX + metadata.",
    )
    parser.add_argument("--dataset", required=True, type=Path, help="Path to SignaDatasetV1 JSON file.")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for ONNX + meta JSON.")
    parser.add_argument("--epochs", type=int, default=60, help="Maximum epochs per fold (default: 60).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args(argv)

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))

    def _log_progress(info: dict) -> None:
        print(f"[{info['progressPct']:5.1f}%] ({info['stage']}) {info['message']}")

    meta = train_pipeline(
        dataset=dataset,
        out_dir=args.out,
        progress_cb=_log_progress,
        epochs=args.epochs,
        seed=args.seed,
    )
    report = meta["evalReport"]
    print(
        f"Selesai: splitMode={report['splitMode']} verdict={report['verdict']} "
        f"macroF1={report['macroF1']:.4f} ece={report['ece']:.4f} "
        f"thr={meta['threshold']:.2f} fpr/min={report['streamingTransitionFprPerMin']:.2f}"
    )


if __name__ == "__main__":
    main()
