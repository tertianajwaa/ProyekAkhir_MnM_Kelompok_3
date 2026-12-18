export const FEATURE_SCHEMA_VERSION = 'signa-19ch-50hz-v1' as const;
export const FEATURE_CHANNELS = 19;
export const WINDOW_FRAMES = 50;
export const TARGET_HZ = 50;
export const TRANSITION_LABEL_ID = '__TRANSISI__' as const;

export type GestureKind = 'statis' | 'dinamis' | 'transisi';
export type EngineMode = 'otomatis' | 'tahap1';
export type SplitMode = 'cross-user' | 'cross-session' | 'single-session';
export type QualityVerdict = 'SIAP_PAKAI' | 'PERLU_DATA';

export interface TrainingLabel {
  id: string;
  nama: string;
  ucapan: string;
  kind: GestureKind;
}

export interface CompactFrame {
  tMs: number;
  jari: [number, number, number, number, number];
  q: [number, number, number, number] | null;
  a: [number, number, number] | null;
  g: number;
}

export interface ClipQuality {
  hz: number;
  maxGapMs: number;
  hasOrientation: boolean;
  ok: boolean;
  issues: string[];
}

export interface TrainingClip {
  clipId: string;
  labelId: string;
  userId: string;
  sessionId: string;
  recordedAt: string;
  qM: [number, number, number, number] | null;
  durationMs: number;
  frames: CompactFrame[];
  quality: ClipQuality;
}

export interface SignaDatasetV1 {
  version: 1;
  featureSchema: typeof FEATURE_SCHEMA_VERSION;
  labels: TrainingLabel[];
  clips: TrainingClip[];
}

export interface ClassEvalMetric {
  labelId: string;
  nama: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ConfusedPair {
  actualId: string;
  actualNama: string;
  predictedId: string;
  predictedNama: string;
  count: number;
}

export interface EvalReport {
  splitMode: SplitMode;
  verdict: QualityVerdict;
  macroF1: number;
  accuracy: number;
  ece: number;
  streamingTransitionFprPerMin: number;
  perClass: ClassEvalMetric[];
  confusionMatrix: number[][];
  topConfusions: ConfusedPair[];
  warnings: string[];
}

export interface SignaModelMeta {
  version: 1;
  featureSchema: typeof FEATURE_SCHEMA_VERSION;
  trainedAt: string;
  usesOrientation: boolean;
  referenceQM?: [number, number, number, number] | null;
  labels: TrainingLabel[];
  temperature: number;
  threshold: number;
  emaAlpha: number;
  margin: number;
  persistStrides: number;
  transitionUnlockProb: number;
  evalReport: EvalReport;
}

export interface RecognizedWordEvent {
  id: string;
  nama: string;
  ucapan: string;
}

export interface DecoderCandidate {
  label: TrainingLabel;
  confidence: number;
}

export interface DecoderStepOutput {
  emitted: TrainingLabel | null;
  topK: DecoderCandidate[];
  transitionProb: number;
}

export type ActiveEngineStatus = 'ai' | 'tahap1' | 'ai-fallback-orientasi';

export interface TrainerJobStatus {
  jobId: string;
  status: 'queued' | 'running' | 'done' | 'error';
  stage: string;
  progressPct: number;
  message: string;
  meta?: SignaModelMeta;
  error?: string;
}
