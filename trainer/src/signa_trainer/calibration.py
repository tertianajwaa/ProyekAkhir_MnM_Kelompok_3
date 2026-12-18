"""Temperature scaling, streaming decoder simulation, threshold tuning, and quality verdict."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from signa_trainer.features import TRANSITION_LABEL_ID

DEFAULT_EMA_ALPHA = 0.55
DEFAULT_MARGIN = 0.18
DEFAULT_PERSIST_STRIDES = 2
DEFAULT_UNLOCK_PROB = 0.55
DEFAULT_THRESHOLD = 0.72


def _softmax_2d(logits: np.ndarray, temperature: float) -> np.ndarray:
    t = max(float(temperature), 1e-4)
    scaled = logits.astype(np.float64) / t
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    sums = np.sum(exps, axis=1, keepdims=True)
    return exps / np.maximum(sums, 1e-12)


def _nll(logits: np.ndarray, targets: np.ndarray, temperature: float) -> float:
    t = max(float(temperature), 1e-4)
    scaled = logits.astype(np.float64) / t
    max_val = np.max(scaled, axis=1, keepdims=True)
    log_sum_exp = max_val.squeeze(1) + np.log(np.sum(np.exp(scaled - max_val), axis=1))
    correct_logits = scaled[np.arange(len(targets)), targets]
    return float(np.mean(log_sum_exp - correct_logits))


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Compute 15-bin Expected Calibration Error (ECE)."""
    if len(targets) == 0:
        return 0.0
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correct = (predictions == targets).astype(np.float64)
    n = float(len(targets))
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_acc = float(np.mean(correct[mask]))
        avg_conf = float(np.mean(confidences[mask]))
        ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    """Optimize scalar temperature T in [0.3, 5.0] minimizing OOF NLL; return (T, 15-bin ECE)."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.int64)
    if logits_arr.ndim != 2 or len(targets_arr) == 0:
        return (1.0, 0.0)

    t_min, t_max = 0.3, 5.0
    # Deterministic coarse grid to locate global optimum bracket
    grid = np.linspace(t_min, t_max, 189)
    losses = np.array([_nll(logits_arr, targets_arr, float(t)) for t in grid], dtype=np.float64)
    best_idx = int(np.argmin(losses))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])

    # Golden-section refinement on [lo, hi]
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    fc = _nll(logits_arr, targets_arr, c)
    fd = _nll(logits_arr, targets_arr, d)
    for _ in range(40):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - inv_phi * (hi - lo)
            fc = _nll(logits_arr, targets_arr, c)
        else:
            lo = c
            c = d
            fc = fd
            d = lo + inv_phi * (hi - lo)
            fd = _nll(logits_arr, targets_arr, d)

    best_t = float(np.clip(0.5 * (lo + hi), t_min, t_max))
    probs = _softmax_2d(logits_arr, best_t)
    ece = compute_ece(probs, targets_arr, n_bins=15)
    return (best_t, ece)


class StreamingDecoderSim:
    """Exact Python mirror of app/src/engine/streamingDecoder.ts for offline calibration."""

    def __init__(
        self,
        temperature: float = 1.0,
        threshold: float = DEFAULT_THRESHOLD,
        ema_alpha: float = DEFAULT_EMA_ALPHA,
        margin: float = DEFAULT_MARGIN,
        persist_strides: int = DEFAULT_PERSIST_STRIDES,
        unlock_prob: float = DEFAULT_UNLOCK_PROB,
    ) -> None:
        self.temperature = float(temperature)
        self.threshold = float(threshold)
        self.ema_alpha = float(ema_alpha)
        self.margin = float(margin)
        self.persist_strides = int(persist_strides)
        self.unlock_prob = float(unlock_prob)

        self._p_bar: np.ndarray | None = None
        self._last_emitted_idx: int | None = None
        self._streak_idx: int | None = None
        self._streak_count: int = 0

    def reset(self) -> None:
        self._p_bar = None
        self._last_emitted_idx = None
        self._streak_idx = None
        self._streak_count = 0

    def step(self, logits: np.ndarray | Sequence[float]) -> int | None:
        arr = np.asarray(logits, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            return None

        # Guard against non-finite logits: safe no-op without poisoning p_bar
        if not np.all(np.isfinite(arr)):
            return None

        n = int(arr.size)

        # 1. Temperature-scaled softmax
        t = max(self.temperature, 1e-4)
        scaled = arr / t
        max_scaled = float(np.max(scaled))
        exps = np.exp(scaled - max_scaled)
        sum_exp = float(np.sum(exps))
        if sum_exp > 0.0:
            probs = exps / sum_exp
        else:
            probs = np.full(n, 1.0 / max(1, n), dtype=np.float64)

        # 2. EMA smoothing
        if self._p_bar is None:
            self._p_bar = probs.copy()
        else:
            self._p_bar = self.ema_alpha * probs + (1.0 - self.ema_alpha) * self._p_bar

        trans_prob = float(self._p_bar[0])

        # 3. Rank non-transition candidates (idx >= 1)
        word_indices = list(range(1, n))
        word_indices.sort(key=lambda idx: float(self._p_bar[idx]), reverse=True)

        top1_idx = word_indices[0] if word_indices else None
        top1_prob = float(self._p_bar[top1_idx]) if top1_idx is not None else 0.0
        top2_prob = float(self._p_bar[word_indices[1]]) if len(word_indices) > 1 else 0.0

        # 4. Hysteresis + margin + repeat-unlock state machine
        emitted: int | None = None

        if trans_prob >= self.unlock_prob:
            self._last_emitted_idx = None
            self._streak_idx = None
            self._streak_count = 0
        elif (
            top1_idx is not None
            and top1_prob >= self.threshold
            and top1_prob > trans_prob
            and (top1_prob - top2_prob) >= self.margin
        ):
            if self._streak_idx == top1_idx:
                self._streak_count += 1
            else:
                self._streak_idx = top1_idx
                self._streak_count = 1

            if self._streak_count >= self.persist_strides and top1_idx != self._last_emitted_idx:
                self._last_emitted_idx = top1_idx
                emitted = top1_idx
        else:
            self._streak_idx = None
            self._streak_count = 0

        return emitted


def tune_streaming_threshold(
    val_streams: list[tuple[np.ndarray, int]],
    temperature: float,
    stride_sec: float = 0.1,
) -> tuple[float, float]:
    """Sweep threshold in [0.55, 0.92] (step 0.02) maximizing word F1 with FPR <= 2.0/min."""
    if not val_streams:
        return (DEFAULT_THRESHOLD, 0.0)

    thresholds = [round(0.55 + 0.02 * i, 2) for i in range(19)]
    if thresholds[-1] < 0.92:
        thresholds.append(0.92)

    trans_streams = [s for s, idx in val_streams if idx == 0 and len(s) > 0]
    word_streams = [(s, idx) for s, idx in val_streams if idx > 0 and len(s) > 0]

    results: list[tuple[float, float, float]] = []  # (threshold, word_f1, fpr_per_min)

    for thr in thresholds:
        dec = StreamingDecoderSim(
            temperature=temperature,
            threshold=thr,
            ema_alpha=DEFAULT_EMA_ALPHA,
            margin=DEFAULT_MARGIN,
            persist_strides=DEFAULT_PERSIST_STRIDES,
            unlock_prob=DEFAULT_UNLOCK_PROB,
        )
        tp = 0
        fp = 0
        fn = 0
        trans_emissions = 0
        trans_duration_sec = 0.0

        # 1. Measure false-positive rate per minute across all held-out transition streams
        for stream_logits in trans_streams:
            dec.reset()
            for row in stream_logits:
                if dec.step(row) is not None:
                    trans_emissions += 1
            trans_duration_sec += len(stream_logits) * stride_sec

        #    so cross-clip EMA settling and repeat-unlock are exercised honestly.
        dec.reset()
        for k, (stream_logits, true_idx) in enumerate(word_streams):
            if trans_streams:
                lead_in = trans_streams[k % len(trans_streams)][:3]
                for row in lead_in:
                    dec.step(row)
            else:
                dec.reset()

            emitted: list[int] = []
            for row in stream_logits:
                out = dec.step(row)
                if out is not None:
                    emitted.append(out)

            correct_count = emitted.count(true_idx)
            wrong_count = len(emitted) - correct_count
            if correct_count >= 1:
                tp += 1
                fp += wrong_count + (correct_count - 1)
            else:
                fn += 1
                fp += wrong_count

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        word_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        trans_min = trans_duration_sec / 60.0
        fpr_per_min = (trans_emissions / trans_min) if trans_min > 1e-9 else 0.0
        results.append((thr, word_f1, fpr_per_min))

    feasible = [r for r in results if r[2] <= 2.0]
    if feasible:
        # Maximize word_f1, break ties by lower fpr_per_min, then threshold closest to 0.72
        best = max(feasible, key=lambda r: (round(r[1], 6), -round(r[2], 6), -abs(r[0] - DEFAULT_THRESHOLD)))
        return (float(best[0]), float(best[2]))

    # Fallback: minimize fpr_per_min, break ties by higher word_f1, then higher threshold
    best = min(results, key=lambda r: (round(r[2], 6), -round(r[1], 6), -r[0]))
    return (float(best[0]), float(best[2]))


def build_quality_verdict(
    split_mode: str,
    macro_f1: float,
    per_class_metrics: list[dict],
    fpr_per_min: float,
) -> tuple[str, list[str]]:
    """Evaluate honest deployment readiness verdict and Indonesian guidance warnings."""
    warnings: list[str] = []
    word_metrics = [m for m in per_class_metrics if m.get("labelId") != TRANSITION_LABEL_ID]
    min_word_f1 = min((float(m["f1"]) for m in word_metrics), default=0.0)
    weak_words = [m for m in word_metrics if float(m["f1"]) < 0.80]

    if split_mode == "single-session":
        verdict = "PERLU_DATA"
        warnings.append(
            "Validasi masih 1 sesi — tambahkan sesi lepas-pasang atau pengguna lain untuk skor nyata."
        )
    elif split_mode == "cross-user":
        ready = macro_f1 >= 0.88 and min_word_f1 >= 0.78 and fpr_per_min <= 2.0
        verdict = "SIAP_PAKAI" if ready else "PERLU_DATA"
    else:
        # cross-session
        ready = macro_f1 >= 0.90 and min_word_f1 >= 0.80 and fpr_per_min <= 2.0
        verdict = "SIAP_PAKAI" if ready else "PERLU_DATA"

    if verdict == "PERLU_DATA":
        if weak_words:
            weak_desc = ", ".join(f"{m['nama']} (F1 {float(m['f1']):.2f})" for m in weak_words)
            warnings.append(
                f"Performa beberapa kata masih rendah (F1 < 0.80): {weak_desc}. Tambahkan rekaman variasi untuk kata tersebut."
            )
        if fpr_per_min > 2.0:
            warnings.append(
                f"False positive saat jeda/transisi masih tinggi ({fpr_per_min:.1f}/menit, target <= 2.0/menit). Tambahkan rekaman kelas Transisi."
            )
        if split_mode == "cross-user" and macro_f1 < 0.88 and not weak_words:
            warnings.append(
                f"Skor Macro F1 lintas pengguna ({macro_f1:.2f}) masih di bawah target 0.88. Tambahkan data variasi antar pengguna."
            )
        elif split_mode == "cross-session" and macro_f1 < 0.90 and not weak_words:
            warnings.append(
                f"Skor Macro F1 lintas sesi ({macro_f1:.2f}) masih di bawah target 0.90. Tambahkan sesi rekaman lepas-pasang."
            )

    return (verdict, warnings)
