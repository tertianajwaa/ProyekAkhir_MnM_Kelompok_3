import {
  DecoderCandidate,
  DecoderStepOutput,
  SignaModelMeta,
  TrainingLabel,
} from '../types/ai';

export class AiStreamingDecoder {
  private readonly meta: SignaModelMeta;
  private pBar: Float64Array | null = null;
  private lastEmittedId: string | null = null;
  private streakId: string | null = null;
  private streakCount = 0;

  constructor(meta: SignaModelMeta) {
    this.meta = meta;
  }

  reset(): void {
    this.pBar = null;
    this.lastEmittedId = null;
    this.streakId = null;
    this.streakCount = 0;
  }

  step(logits: Float32Array | number[]): DecoderStepOutput {
    const n = this.meta.labels.length;
    if (logits.length !== n) {
      throw new Error(
        `Dimensi keluaran model (${logits.length}) tidak cocok dengan jumlah kelas (${n}).`
      );
    }

    // Guard against non-finite logits: return safe no-op without poisoning pBar
    for (let i = 0; i < n; i++) {
      if (!Number.isFinite(logits[i])) {
        if (this.pBar === null) {
          return { emitted: null, topK: [], transitionProb: 0 };
        }
        const safeCandidates: DecoderCandidate[] = [];
        for (let j = 1; j < n; j++) {
          safeCandidates.push({
            label: this.meta.labels[j],
            confidence: this.pBar[j],
          });
        }
        safeCandidates.sort((a, b) => b.confidence - a.confidence);
        return {
          emitted: null,
          topK: safeCandidates.slice(0, 3),
          transitionProb: this.pBar[0],
        };
      }
    }

    // 1. Temperature-scaled softmax
    const T = Math.max(this.meta.temperature, 1e-4);
    let maxScaled = -Infinity;
    for (let i = 0; i < n; i++) {
      const scaled = logits[i] / T;
      if (scaled > maxScaled) maxScaled = scaled;
    }

    const probs = new Float64Array(n);
    let sumExp = 0;
    for (let i = 0; i < n; i++) {
      const e = Math.exp(logits[i] / T - maxScaled);
      probs[i] = e;
      sumExp += e;
    }
    const invSum = sumExp > 0 ? 1 / sumExp : 1 / Math.max(1, n);
    for (let i = 0; i < n; i++) {
      probs[i] *= invSum;
    }

    // 2. Exponential Moving Average (EMA) smoothing
    const alpha = this.meta.emaAlpha;
    if (this.pBar === null) {
      this.pBar = probs;
    } else {
      const oneMinusAlpha = 1 - alpha;
      for (let i = 0; i < n; i++) {
        this.pBar[i] = alpha * probs[i] + oneMinusAlpha * this.pBar[i];
      }
    }

    const transitionProb = this.pBar[0];

    // 3. Rank non-transition candidates (idx >= 1)
    const candidates: DecoderCandidate[] = [];
    for (let i = 1; i < n; i++) {
      candidates.push({
        label: this.meta.labels[i],
        confidence: this.pBar[i],
      });
    }
    candidates.sort((a, b) => b.confidence - a.confidence);

    const topK = candidates.slice(0, 3);
    const top1 = candidates[0] ?? null;
    const top1Prob = top1 ? top1.confidence : 0;
    const top2Prob = candidates.length > 1 ? candidates[1].confidence : 0;

    // 4. Hysteresis + margin + repeat-unlock state machine
    let emitted: TrainingLabel | null = null;

    if (transitionProb >= this.meta.transitionUnlockProb) {
      this.lastEmittedId = null;
      this.streakId = null;
      this.streakCount = 0;
    } else if (
      top1 !== null &&
      top1Prob >= this.meta.threshold &&
      top1Prob > transitionProb &&
      top1Prob - top2Prob >= this.meta.margin
    ) {
      if (this.streakId === top1.label.id) {
        this.streakCount += 1;
      } else {
        this.streakId = top1.label.id;
        this.streakCount = 1;
      }

      if (
        this.streakCount >= this.meta.persistStrides &&
        top1.label.id !== this.lastEmittedId
      ) {
        this.lastEmittedId = top1.label.id;
        emitted = top1.label;
      }
    } else {
      this.streakId = null;
      this.streakCount = 0;
    }

    return {
      emitted,
      topK,
      transitionProb,
    };
  }
}
