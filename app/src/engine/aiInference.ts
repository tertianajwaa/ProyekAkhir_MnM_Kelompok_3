import * as ort from 'onnxruntime-web/wasm';
import {
  CompactFrame,
  DecoderStepOutput,
  FEATURE_CHANNELS,
  SignaModelMeta,
  WINDOW_FRAMES,
} from '../types/ai';
import { extractWindow19x50, resampleClipTo50Hz } from './features19';
import { AiStreamingDecoder } from './streamingDecoder';
import { validateModelMeta } from './trainingDb';

const RING_BUFFER_MS = 1200;
const MIN_SPAN_MS = 980;
const STRIDE_MS = 100;

export class AiInferenceEngine {
  private session: ort.InferenceSession | null = null;
  private _meta: SignaModelMeta | null = null;
  private decoder: AiStreamingDecoder | null = null;
  private buffer: CompactFrame[] = [];
  private lastRunTMs = -Infinity;
  private running = false;
  private _lastInferenceMs = 0;
  private inputName = 'features';
  private outputName = 'logits';
  private sessionEpoch = 0;
  private inFlightRun: Promise<void> | null = null;

  get isReady(): boolean {
    return this.session !== null && this._meta !== null && this.decoder !== null;
  }

  get meta(): SignaModelMeta | null {
    return this._meta;
  }

  get lastInferenceMs(): number {
    return this._lastInferenceMs;
  }

  async load(onnxBytes: ArrayBuffer, meta: SignaModelMeta): Promise<void> {
    const validMeta = validateModelMeta(meta);
    const startEpoch = this.sessionEpoch;

    ort.env.wasm.wasmPaths = { wasm: '/ort/ort-wasm-simd-threaded.wasm' };
    ort.env.wasm.numThreads = 1;

    // Create new session BEFORE touching existing working session (atomic swap)
    const newSession = await ort.InferenceSession.create(new Uint8Array(onnxBytes), {
      executionProviders: ['wasm'],
    });

    // if dispose
    if (this.sessionEpoch !== startEpoch) {
      try {
        await newSession.release();
      } catch {
        // Ignore release errors
      }
      return;
    }

    const prevSession = this.session;
    const prevInFlight = this.inFlightRun;

    // Invalidate any in-flight run on the old session
    this.sessionEpoch += 1;
    const swapEpoch = this.sessionEpoch;

    if (prevInFlight) {
      await prevInFlight.catch(() => {});
    }

    if (prevSession) {
      try {
        await prevSession.release();
      } catch {
        // Ignore release errors during swap
      }
    }

    // check again in case dispose
    if (this.sessionEpoch !== swapEpoch) {
      try {
        await newSession.release();
      } catch {
        // Ignore release errors
      }
      return;
    }

    this.inputName = newSession.inputNames.includes('features')
      ? 'features'
      : (newSession.inputNames[0] ?? 'features');
    this.outputName = newSession.outputNames.includes('logits')
      ? 'logits'
      : (newSession.outputNames[0] ?? 'logits');

    this.session = newSession;
    this._meta = validMeta;
    this.decoder = new AiStreamingDecoder(validMeta);
    this.running = false;
    this._lastInferenceMs = 0;
    this.reset();
  }

  async dispose(): Promise<void> {
    this.sessionEpoch += 1;
    const prevSession = this.session;
    const prevInFlight = this.inFlightRun;

    this.session = null;
    this._meta = null;
    this.decoder = null;
    this.buffer = [];
    this.lastRunTMs = -Infinity;
    this._lastInferenceMs = 0;

    if (prevInFlight) {
      await prevInFlight.catch(() => {});
    }

    this.running = false;

    if (prevSession) {
      try {
        await prevSession.release();
      } catch {
        // Ignore release errors during teardown
      }
    }
  }

  reset(): void {
    this.buffer = [];
    this.lastRunTMs = -Infinity;
    this.decoder?.reset();
  }

  async pushFrame(
    frame: CompactFrame,
    qM: [number, number, number, number] | null = null
  ): Promise<DecoderStepOutput | null> {
    if (!Number.isFinite(frame.tMs)) {
      return null;
    }

    if (!this.session || !this.decoder) {
      return null;
    }

    if (
      this.buffer.length > 0 &&
      frame.tMs < this.buffer[this.buffer.length - 1].tMs - 500
    ) {
      this.reset();
    }

    this.buffer.push(frame);

    const cutoffMs = frame.tMs - RING_BUFFER_MS;
    let dropCount = 0;
    while (dropCount < this.buffer.length && this.buffer[dropCount].tMs < cutoffMs) {
      dropCount++;
    }
    if (dropCount > 0) {
      this.buffer.splice(0, dropCount);
    }

    if (this.buffer.length < 2) {
      return null;
    }

    const spanMs = this.buffer[this.buffer.length - 1].tMs - this.buffer[0].tMs;
    if (spanMs < MIN_SPAN_MS) {
      return null;
    }

    if (frame.tMs - this.lastRunTMs < STRIDE_MS) {
      return null;
    }

    if (this.running) {
      return null;
    }

    const epoch = this.sessionEpoch;
    const session = this.session;
    this.running = true;
    this.lastRunTMs = frame.tMs;

    let featuresTensor: ort.Tensor | null = null;
    let results: ort.InferenceSession.OnnxValueMapType | null = null;

    let resolveInFlight!: () => void;
    const inFlight = new Promise<void>((resolve) => {
      resolveInFlight = resolve;
    });
    this.inFlightRun = inFlight;

    try {
      const frames50Hz = resampleClipTo50Hz(this.buffer);
      if (frames50Hz.length < WINDOW_FRAMES) {
        return null;
      }

      const startIdx = Math.max(0, frames50Hz.length - WINDOW_FRAMES);
      const featuresData = extractWindow19x50(frames50Hz, qM, startIdx);

      featuresTensor = new ort.Tensor('float32', featuresData, [
        1,
        FEATURE_CHANNELS,
        WINDOW_FRAMES,
      ]);

      const t0 = performance.now();
      const feeds: Record<string, ort.Tensor> = { [this.inputName]: featuresTensor };
      results = await session.run(feeds);

      if (epoch !== this.sessionEpoch || !this.decoder) {
        return null;
      }

      this._lastInferenceMs = Math.round((performance.now() - t0) * 10) / 10;

      const outTensor = results[this.outputName] ?? Object.values(results)[0];
      if (!outTensor) {
        return null;
      }

      const logits = outTensor.data as Float32Array;
      return this.decoder.step(logits);
    } finally {
      try {
        featuresTensor?.dispose();
      } catch {
        // Ignore tensor disposal errors
      }
      if (results) {
        for (const tensor of Object.values(results)) {
          try {
            tensor.dispose();
          } catch {
            // Ignore tensor disposal errors
          }
        }
      }
      if (epoch === this.sessionEpoch) {
        this.running = false;
      }
      if (this.inFlightRun === inFlight) {
        this.inFlightRun = null;
      }
      resolveInFlight();
    }
  }
}
