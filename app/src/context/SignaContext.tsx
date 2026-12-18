import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import {
  CAL_MS,
  CalibrationProfile,
  CalStepId,
  DemoState,
  DYNAMIC_END_QUIET_MS,
  DYNAMIC_MISS_HOLD_MS,
  DYNAMIC_POST_HOLD_MS,
  Features,
  GestureEntry,
  HOLD_LEGACY_MS,
  HOLD_MS,
  MARGIN_GERAK,
  MARGIN_JARI,
  MARGIN_SUDUT,
  MAX_CLAUSE_WORDS,
  OverlayState,
  PersistedData,
  RawFrame,
  RecognitionCandidate,
  RECORD_MS,
  RECORD_REPS,
  SerialInfoGyro,
  SettingsData,
  SourceKind,
  STABLE_GYRO_MAX,
  TabId,
  ToastState,
  TOL_GERAK_MIN,
  TOL_JARI_MIN,
  TOL_SUDUT_MIN,
  TRANSITION_RESET_MS,
  View3DMode,
  WINDOW_LEGACY_MS,
  WINDOW_MS,
} from '../types/signa';
import {
  analyzeWindowStability,
  attachDynamicTemplate,
  averageFeatures,
  averageQuat,
  averageRawFrames,
  buildTrajectoryPath,
  clamp,
  computeAxisRates,
  computeSweepCalibrationBounds,
  extractFeatures,
  FingerOneEuroBank,
  isCalibrationComplete,
  isMovingFrame,
  matchDynamicGesture,
  matchStaticGesture,
  rotationAxisBetween,
  sliceMotionSegment,
  wrap180,
} from '../engine/recognition';
import {
  clearPersistedData,
  createSampleGestures,
  exportDictionaryJson,
  loadPersistedData,
  makeGestureId,
  parseImportedDictionary,
  savePersistedData,
} from '../engine/storage';
import {
  getSortedVoices,
  hasSpeechSynthesis,
  playBeep,
  speechQueue,
  speakText,
} from '../engine/audio';
import {
  ActiveEngineStatus,
  CompactFrame,
  RecognizedWordEvent,
  SignaModelMeta,
} from '../types/ai';
import { AiInferenceEngine } from '../engine/aiInference';
import { resolveActiveEngine } from '../engine/engineRouting';
import { toCompactFrame } from '../engine/features19';
import { clearActiveModel, loadActiveModel, saveActiveModel } from '../engine/trainingDb';
import { isWebSerialSupported, SerialConnectionManager } from '../engine/serial';

const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));

const EMPTY_OVERLAY: OverlayState = {
  open: false,
  langkah: '',
  judul: '',
  angka: '',
  info: '',
  progres: false,
  progresPct: 0,
  ok: false,
  batal: true,
};

interface SignaContextValue {
  activeTab: TabId;
  setActiveTab: (tab: TabId) => void;
  source: SourceKind;
  webSerialSupported: boolean;
  data: PersistedData;
  calibrationDone: boolean;
  gyroCalDoneThisSession: boolean;

  // Live telemetry (UI-throttled)
  liveFrame: RawFrame | null;
  liveFeatures: Features | null;
  mpuAvailable: boolean;
  liveHz: number;
  isTransitioning: boolean;
  topCandidates: RecognitionCandidate[];

  // Recognition output
  recognizedWord: string;
  recognizedId: string | null;
  matchHint: string;
  sentence: string[];
  recognitionPulseAt: number;

  // Stage 2 AI offline model & training capture
  aiModelMeta: SignaModelMeta | null;
  activeEngineStatus: ActiveEngineStatus;
  aiInferenceMs: number;
  activateAiModel: (onnxBytes: ArrayBuffer, meta: SignaModelMeta) => Promise<void>;
  clearAiModel: () => Promise<void>;
  captureTrainingTake: (opts: {
    durationMs: number;
    langkah: string;
    judul: string;
    info: string;
    countdownSec?: number;
    requireOrientation?: boolean;
  }) => Promise<CompactFrame[] | null>;

  // 3D viewport state & ref accessor
  view3DMode: View3DMode;
  setView3DMode: (m: View3DMode) => void;
  showAxes: boolean;
  setShowAxes: (v: boolean) => void;
  showTrackingNodes: boolean;
  setShowTrackingNodes: (v: boolean) => void;
  activeCalStep: CalStepId;
  setActiveCalStep: (s: CalStepId) => void;
  previewPose: number[] | null;
  setPreviewPose: (p: number[] | null) => void;
  resetCameraNonce: number;
  triggerResetCamera: () => void;
  getLive3DRefs: () => {
    frame: RawFrame | null;
    features: Features | null;
    mpuAvailable: boolean;
    qMap: [number, number, number, number] | null | undefined;
    qRef: [number, number, number, number] | null;
    setQRef: (q: [number, number, number, number]) => void;
  };

  // Demo mode
  demo: DemoState;
  activePresetId: string | null;
  updateDemo: (patch: Partial<DemoState>, presetId?: string | null) => void;

  // Actions
  connectSerial: () => Promise<void>;
  startDemo: () => Promise<void>;
  disconnect: (silent?: boolean) => Promise<void>;
  alignDirection: () => void;

  // Calibration actions
  runGyroCalibration: () => void;
  runAxisCalibration: () => void;
  runFingerCalibration: (kind: 'buka' | 'kepal') => void;
  runSweepFingerCalibration: () => void;
  saveCalibrationProfile: (nama: string) => void;
  applyCalibrationProfile: (id: string) => void;
  deleteCalibrationProfile: (id: string) => void;
  applyModelReferenceQM: () => void;

  // Dictionary actions
  recordGesture: (nama: string, ucapan: string, replaceId?: string) => void;
  deleteGesture: (id: string) => void;
  loadSampleGestures: () => void;
  exportDictionary: () => void;
  importDictionaryFile: (file: File) => void;

  // Sentence & TTS actions
  voices: SpeechSynthesisVoice[];
  speakSentence: () => void;
  speakCustom: (text: string) => void;
  removeLastWord: () => void;
  clearSentence: () => void;

  // Settings
  updateSettings: (patch: Partial<SettingsData>) => void;
  resetAllData: () => void;

  // Overlay & Toast
  overlay: OverlayState;
  cancelOverlay: () => void;
  closeOverlay: () => void;
  toast: ToastState;
  showToast: (teks: string, jenis?: ToastState['jenis'], ms?: number) => void;
}

const SignaContext = createContext<SignaContextValue | null>(null);

export const SignaProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [activeTab, setActiveTab] = useState<TabId>('live');
  const [source, setSource] = useState<SourceKind>(null);
  const [data, setData] = useState<PersistedData>(() => loadPersistedData());
  const [gyroCalDoneThisSession, setGyroCalDoneThisSession] = useState(false);

  const [liveFrame, setLiveFrame] = useState<RawFrame | null>(null);
  const [liveFeatures, setLiveFeatures] = useState<Features | null>(null);
  const [mpuAvailable, setMpuAvailable] = useState(false);
  const [liveHz, setLiveHz] = useState(0);
  const [isTransitioning, setIsTransitioning] = useState(false);
  const [topCandidates, setTopCandidates] = useState<RecognitionCandidate[]>([]);

  const [recognizedWord, setRecognizedWord] = useState('');
  const [recognizedId, setRecognizedId] = useState<string | null>(null);
  const [matchHint, setMatchHint] = useState(
    'Hubungkan perangkat atau aktifkan simulasi untuk mulai menerjemahkan.'
  );
  const [sentence, setSentence] = useState<string[]>([]);
  const [recognitionPulseAt, setRecognitionPulseAt] = useState(0);

  const [aiModelMeta, setAiModelMeta] = useState<SignaModelMeta | null>(null);
  const [activeEngineStatus, setActiveEngineStatus] = useState<ActiveEngineStatus>('tahap1');
  const [aiInferenceMs, setAiInferenceMs] = useState(0);

  const [view3DMode, setView3DMode] = useState<View3DMode>('dual');
  const [showAxes, setShowAxes] = useState(false);
  const [showTrackingNodes, setShowTrackingNodes] = useState(true);
  const [activeCalStep, setActiveCalStep] = useState<CalStepId>('gyro');
  const [previewPose, setPreviewPose] = useState<number[] | null>(null);
  const [resetCameraNonce, setResetCameraNonce] = useState(0);

  const [demo, setDemo] = useState<DemoState>({
    jari: [0, 0, 0, 0, 0],
    roll: 0,
    pitch: 0,
    lambai: 0,
  });
  const [activePresetId, setActivePresetId] = useState<string | null>(null);

  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [overlay, setOverlay] = useState<OverlayState>(EMPTY_OVERLAY);
  const [toast, setToast] = useState<ToastState>({ open: false, teks: '', jenis: 'info' });

  // high-frequency mutable engine refs
  const dataRef = useRef(data);
  dataRef.current = data;
  const sourceRef = useRef<SourceKind>(source);
  sourceRef.current = source;
  const demoRef = useRef(demo);
  demoRef.current = demo;
  const voicesRef = useRef(voices);
  voicesRef.current = voices;

  const serialRef = useRef(new SerialConnectionManager());
  const aiEngineRef = useRef(new AiInferenceEngine());
  const modelOpSeqRef = useRef(0);
  const activeEngineStatusRef = useRef<ActiveEngineStatus>('tahap1');
  const aiInferenceMsRef = useRef(0);
  const demoTimerRef = useRef<number | null>(null);
  const frameRef = useRef<RawFrame | null>(null);
  const featuresRef = useRef<Features | null>(null);
  const mpuRef = useRef(false);
  const lastFrameAtRef = useRef(0);
  const dtSecRef = useRef(0.02);
  const qRef = useRef<[number, number, number, number] | null>(null);
  const fingerFilterRef = useRef(new FingerOneEuroBank());

  const windowRef = useRef<Array<{ t: number; f: Features }>>([]);
  const candidateRef = useRef<string | null>(null);
  const candidateAtRef = useRef(0);
  const lastMatchedIdRef = useRef<string | null>(null);
  const transitionSinceRef = useRef<number | null>(null);
  const isTransitioningRef = useRef(false);
  const topCandidatesRef = useRef<RecognitionCandidate[]>([]);
  const holdStaticUntilRef = useRef(0);
  const preMotionRef = useRef<RawFrame[]>([]);
  const segRef = useRef<{ frames: RawFrame[]; start: number; end: number } | null>(null);
  const pendingClauseRef = useRef<string[]>([]);
  const clauseTimerRef = useRef<number | null>(null);

  const busyRef = useRef(false);
  const cancelRef = useRef(false);
  const recordBufferRef = useRef<RawFrame[] | null>(null);
  const compactRecordBufferRef = useRef<{ t0: number; frames: CompactFrame[] } | null>(null);
  const gyroReplyResolverRef = useRef<((d: SerialInfoGyro) => void) | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const webSerialSupported = isWebSerialSupported();
  const calibrationDone = isCalibrationComplete(data.kal);

  const showToast = useCallback(
    (teks: string, jenis: ToastState['jenis'] = 'info', ms = 3500) => {
      setToast({ open: true, teks, jenis });
      if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
      toastTimerRef.current = window.setTimeout(() => {
        setToast((prev) => ({ ...prev, open: false }));
      }, ms);
    },
    []
  );

  const persist = useCallback((updater: (prev: PersistedData) => PersistedData) => {
    setData((prev) => {
      const next = updater(prev);
      dataRef.current = next;
      savePersistedData(next);
      return next;
    });
  }, []);

  const clearPendingClause = useCallback(() => {
    if (clauseTimerRef.current !== null) {
      window.clearTimeout(clauseTimerRef.current);
      clauseTimerRef.current = null;
    }
    pendingClauseRef.current = [];
  }, []);

  const flushPendingClause = useCallback(() => {
    if (clauseTimerRef.current !== null) {
      window.clearTimeout(clauseTimerRef.current);
      clauseTimerRef.current = null;
    }
    if (pendingClauseRef.current.length === 0) return;
    const phrase = pendingClauseRef.current.join(' ');
    pendingClauseRef.current = [];
    speechQueue.enqueue(phrase, dataRef.current.set, voicesRef.current, false);
  }, []);

  const resetDetection = useCallback(() => {
    windowRef.current = [];
    candidateRef.current = null;
    lastMatchedIdRef.current = null;
    transitionSinceRef.current = null;
    isTransitioningRef.current = false;
    topCandidatesRef.current = [];
    segRef.current = null;
    preMotionRef.current = [];
    fingerFilterRef.current.reset();
    aiEngineRef.current.reset();
  }, []);

  // Load persisted Stage 2 AI model from IndexedDB on boot & dispose on unmount
  useEffect(() => {
    let cancelled = false;
    const opId = ++modelOpSeqRef.current;
    const engine = aiEngineRef.current;
    loadActiveModel()
      .then(async (stored) => {
        if (cancelled || opId !== modelOpSeqRef.current || !stored) return;
        await engine.load(stored.onnxBytes, stored.meta);
        if (cancelled || opId !== modelOpSeqRef.current) return;
        setAiModelMeta(engine.meta);
        const hasLiveOrientation = Boolean(frameRef.current?.mpu && frameRef.current?.q);
        const hasEffectiveQM = Boolean(
          dataRef.current.kal.qM ||
            (dataRef.current.set.useModelReferenceQM && engine.meta?.referenceQM)
        );
        const status = resolveActiveEngine(
          dataRef.current.set.engineMode,
          engine.meta,
          hasLiveOrientation,
          hasEffectiveQM,
          dataRef.current.set.pakaiMPU
        );
        activeEngineStatusRef.current = status;
        setActiveEngineStatus(status);
      })
      .catch(() => {
        // Fall back safely to Stage 1 if IndexedDB or stored model is unavailable
      });

    return () => {
      cancelled = true;
      modelOpSeqRef.current += 1;
      engine.dispose().catch(() => {});
    };
  }, []);

  useEffect(() => {
    const prevStatus = activeEngineStatusRef.current;
    const hasLiveOrientation = Boolean(frameRef.current?.mpu && frameRef.current?.q);
    const hasEffectiveQM = Boolean(
      data.kal.qM || (data.set.useModelReferenceQM && aiModelMeta?.referenceQM)
    );
    const status = resolveActiveEngine(
      data.set.engineMode,
      aiModelMeta,
      hasLiveOrientation,
      hasEffectiveQM,
      data.set.pakaiMPU
    );
    activeEngineStatusRef.current = status;
    if (prevStatus === 'ai' && status !== 'ai') {
      aiEngineRef.current.reset();
      aiInferenceMsRef.current = 0;
      setAiInferenceMs(0);
    }
    setActiveEngineStatus(status);
  }, [data.set.engineMode, data.set.pakaiMPU, data.kal.qM, aiModelMeta]);

  // Apply large-text accessibility toggle to <html>
  useEffect(() => {
    document.documentElement.classList.toggle('teks-besar', data.set.teksBesar);
  }, [data.set.teksBesar]);

  // Load TTS voices
  useEffect(() => {
    if (!hasSpeechSynthesis) return;
    const sync = () => setVoices(getSortedVoices());
    sync();
    window.speechSynthesis.onvoiceschanged = sync;
    return () => {
      window.speechSynthesis.onvoiceschanged = null;
    };
  }, []);

  // throttle live telemetry state to react ui
  useEffect(() => {
    const id = window.setInterval(() => {
      if (sourceRef.current && frameRef.current && performance.now() - lastFrameAtRef.current > 2000) {
        frameRef.current = null;
        featuresRef.current = null;
        isTransitioningRef.current = false;
        topCandidatesRef.current = [];
      }
      setLiveFrame(frameRef.current);
      setLiveFeatures(featuresRef.current);
      setMpuAvailable(mpuRef.current);
      setIsTransitioning(isTransitioningRef.current);
      setTopCandidates(topCandidatesRef.current);
      setActiveEngineStatus(activeEngineStatusRef.current);
      setAiInferenceMs(aiInferenceMsRef.current);
      setLiveHz(
        frameRef.current && dtSecRef.current > 0 ? Math.round(1 / dtSecRef.current) : 0
      );
    }, 80);
    return () => window.clearInterval(id);
  }, []);

  const handleRecognized = useCallback(
    (g: RecognizedWordEvent) => {
      const spoken = g.ucapan || g.nama;
      const curSet = dataRef.current.set;
      setRecognizedWord(g.nama);
      setRecognizedId(g.id);
      setSentence((prev) => [...prev, spoken]);
      setRecognitionPulseAt(performance.now());

      if (!curSet.suara) return;

      if (curSet.modeSuara === 'langsung') {
        speechQueue.speakImmediate(spoken, curSet, voicesRef.current, false);
      } else if (curSet.modeSuara === 'klausa') {
        pendingClauseRef.current.push(spoken);
        if (pendingClauseRef.current.length >= MAX_CLAUSE_WORDS) {
          flushPendingClause();
        } else {
          if (clauseTimerRef.current !== null) window.clearTimeout(clauseTimerRef.current);
          clauseTimerRef.current = window.setTimeout(
            flushPendingClause,
            clamp(curSet.jedaKlausaMs || 950, 400, 2500)
          );
        }
      } else {
        // Default: 'antre' — antrean FIFO agar kata cepat tidak saling memotong
        speechQueue.enqueue(spoken, curSet, voicesRef.current, false);
      }
    },
    [flushPendingClause]
  );

  const receiveFrame = useCallback(
    (frame: RawFrame) => {
      const now = performance.now();
      const curData = dataRef.current;
      const dtSec =
        lastFrameAtRef.current > 0
          ? clamp((now - lastFrameAtRef.current) / 1000, 0.008, 0.2)
          : 0.02;
      dtSecRef.current = 0.85 * dtSecRef.current + 0.15 * dtSec;

      frame.sumbu = computeAxisRates(frameRef.current, frame, curData.kal.qM, dtSec);
      frameRef.current = frame;
      lastFrameAtRef.current = now;
      mpuRef.current = frame.mpu;

      if (recordBufferRef.current) recordBufferRef.current.push(frame);

      const engine = aiEngineRef.current;
      const prevStatus = activeEngineStatusRef.current;
      const hasLiveOrientation = Boolean(frame.mpu && frame.q);
      const effectiveAiQM =
        curData.set.useModelReferenceQM && engine.meta?.referenceQM
          ? engine.meta.referenceQM
          : curData.kal.qM ?? null;
      const engineStatus = resolveActiveEngine(
        curData.set.engineMode,
        engine.isReady ? engine.meta : null,
        hasLiveOrientation,
        Boolean(effectiveAiQM),
        curData.set.pakaiMPU
      );
      activeEngineStatusRef.current = engineStatus;
      if (prevStatus === 'ai' && engineStatus !== 'ai') {
        engine.reset();
        aiInferenceMsRef.current = 0;
      }

      if (!isCalibrationComplete(curData.kal)) {
        featuresRef.current = null;
        return;
      }

      const rawFeat = extractFeatures(frame, curData.kal, curData.set);
      const feat: Features =
        sourceRef.current === 'serial'
          ? { ...rawFeat, jari: fingerFilterRef.current.filter(rawFeat.jari, dtSec) }
          : rawFeat;
      featuresRef.current = feat;

      if (compactRecordBufferRef.current) {
        const buf = compactRecordBufferRef.current;
        if (buf.t0 < 0) buf.t0 = now;
        buf.frames.push(toCompactFrame(frame, feat.jari, now - buf.t0));
      }

      if (busyRef.current) {
        segRef.current = null;
        isTransitioningRef.current = false;
        return;
      }

      // stage 2 ai offline inference path
      if (engineStatus === 'ai') {
        segRef.current = null;
        const compact = toCompactFrame(frame, feat.jari, now);
        engine
          .pushFrame(compact, effectiveAiQM)
          .then((res) => {
            if (!res || busyRef.current || !sourceRef.current || activeEngineStatusRef.current !== 'ai') {
              return;
            }
            aiInferenceMsRef.current = engine.lastInferenceMs;
            const unlockProb = engine.meta?.transitionUnlockProb ?? 0.55;
            if (res.emitted) {
              isTransitioningRef.current = false;
              handleRecognized(res.emitted);
              setMatchHint('Gestur AI cocok.');
            } else if (res.transitionProb >= unlockProb) {
              isTransitioningRef.current = true;
              setMatchHint('Transisi tangan...');
            } else if (res.topK[0]) {
              isTransitioningRef.current = false;
              const pct = Math.round(res.topK[0].confidence * 100);
              setMatchHint(`Hampir cocok dengan "${res.topK[0].label.nama}" (${pct}%).`);
            } else {
              isTransitioningRef.current = false;
            }
          })
          .catch(() => {
            // Keep live stream resilient if an inference call fails
          });
        return;
      }

      const fastMode = curData.set.modeCepat;
      const activeWindowMs = fastMode ? WINDOW_MS : WINDOW_LEGACY_MS;
      const activeHoldMs = fastMode ? HOLD_MS : HOLD_LEGACY_MS;

      windowRef.current.push({ t: now, f: feat });
      while (windowRef.current.length && windowRef.current[0].t < now - activeWindowMs) {
        windowRef.current.shift();
      }

      if (curData.kamus.length === 0) {
        segRef.current = null;
        isTransitioningRef.current = false;
        return;
      }

      // Dynamic gesture segmentation (Multi-Template Weighted DTW)
      if (curData.kamus.some((g) => g.dinamis)) {
        preMotionRef.current = [...preMotionRef.current, frame].slice(-4);
        if (!segRef.current) {
          if (isMovingFrame(frame)) {
            segRef.current = { frames: [...preMotionRef.current], start: now, end: now };
            isTransitioningRef.current = true;
            return;
          }
        } else {
          segRef.current.frames.push(frame);
          if (isMovingFrame(frame)) segRef.current.end = now;
          const quietLimit = fastMode ? DYNAMIC_END_QUIET_MS : 350;
          if (now - segRef.current.end < quietLimit && now - segRef.current.start < 3000) {
            return;
          }
          const sliced = sliceMotionSegment(segRef.current.frames);
          segRef.current = null;
          isTransitioningRef.current = false;
          if (sliced) {
            const path = buildTrajectoryPath(sliced, curData.kal, curData.set);
            const startFeat = extractFeatures(sliced[0], curData.kal, curData.set);
            const { cocok, dekat, ambiguous, topK } = matchDynamicGesture(
              path,
              startFeat,
              curData.kamus,
              curData.set
            );
            topCandidatesRef.current = topK;
            if (cocok) {
              handleRecognized(cocok);
              setMatchHint('Gestur dinamis cocok.');
              holdStaticUntilRef.current = now + (fastMode ? DYNAMIC_POST_HOLD_MS : 1200);
              windowRef.current = [];
              lastMatchedIdRef.current = null;
              transitionSinceRef.current = null;
              return;
            } else if (ambiguous && dekat) {
              setMatchHint(`Gerakan mirip beberapa gestur (terdekat "${dekat.nama}"). Perjelas arahnya.`);
              holdStaticUntilRef.current = now + (fastMode ? DYNAMIC_MISS_HOLD_MS : 800);
              return;
            } else if (dekat) {
              setMatchHint(`Gerakan terbaca, paling dekat dengan "${dekat.nama}".`);
              holdStaticUntilRef.current = now + (fastMode ? DYNAMIC_MISS_HOLD_MS : 800);
              return;
            }
          }
        }
      }

      if (now < holdStaticUntilRef.current) return;
      const minFrames = fastMode ? 4 : 8;
      if (windowRef.current.length < minFrames) return;
      if (now - windowRef.current[0].t < activeWindowMs * 0.72) return;

      const windowFeatures = windowRef.current.map((x) => x.f);

      // Gerbang stabilitas: cegah salah baca saat transisi cepat antar-kata
      // sekaligus buka kunci pengulangan kata yang sama setelah melewati transisi
      if (fastMode) {
        const allowMovingHand = curData.kamus.some((g) => !g.dinamis && g.gerak > STABLE_GYRO_MAX);
        const stability = analyzeWindowStability(windowFeatures, allowMovingHand);
        if (!stability.stable) {
          isTransitioningRef.current = true;
          candidateRef.current = null;
          if (transitionSinceRef.current === null) transitionSinceRef.current = now;
          if (now - transitionSinceRef.current >= TRANSITION_RESET_MS) {
            lastMatchedIdRef.current = null;
          }
          setMatchHint('Transisi tangan...');
          return;
        }
        isTransitioningRef.current = false;
        transitionSinceRef.current = null;
      }

      const avg = averageFeatures(windowFeatures);
      const { cocok, terdekat, rasioTerdekat, ambiguous, runnerUp, topK } = matchStaticGesture(
        avg,
        curData.kamus,
        mpuRef.current,
        curData.set
      );
      topCandidatesRef.current = topK;

      if (cocok) setMatchHint('Gestur cocok.');
      else if (ambiguous && terdekat && runnerUp)
        setMatchHint(`Mirip "${terdekat.nama}" dan "${runnerUp.nama}". Perjelas posisi jari.`);
      else if (terdekat && rasioTerdekat <= 1.35)
        setMatchHint(`Hampir cocok dengan "${terdekat.nama}". Rapikan sedikit posisi tanganmu.`);
      else setMatchHint('Belum ada gestur yang cocok.');

      const matchId = cocok ? cocok.id : null;
      if (matchId !== candidateRef.current) {
        candidateRef.current = matchId;
        candidateAtRef.current = now;
      }
      if (now - candidateAtRef.current >= activeHoldMs && candidateRef.current !== lastMatchedIdRef.current) {
        lastMatchedIdRef.current = candidateRef.current;
        if (cocok) handleRecognized(cocok);
      }
    },
    [handleRecognized]
  );

  const disconnect = useCallback(
    async (silent = false) => {
      const prev = sourceRef.current;
      if (demoTimerRef.current) {
        window.clearInterval(demoTimerRef.current);
        demoTimerRef.current = null;
      }
      await serialRef.current.disconnect();
      sourceRef.current = null;
      setSource(null);
      frameRef.current = null;
      featuresRef.current = null;
      mpuRef.current = false;
      qRef.current = null;
      aiInferenceMsRef.current = 0;
      activeEngineStatusRef.current = resolveActiveEngine(
        dataRef.current.set.engineMode,
        aiEngineRef.current.isReady ? aiEngineRef.current.meta : null,
        false,
        Boolean(dataRef.current.kal.qM),
        dataRef.current.set.pakaiMPU
      );
      clearPendingClause();
      speechQueue.clear();
      resetDetection();
      if (!silent && prev) showToast('Sesi perangkat diakhiri.', 'info');
    },
    [clearPendingClause, resetDetection, showToast]
  );

  const connectSerial = useCallback(async () => {
    const res = await serialRef.current.connect({
      onFrame: receiveFrame,
      onGyroReply: (reply) => {
        if (gyroReplyResolverRef.current) gyroReplyResolverRef.current(reply);
      },
      onReady: (mpu) => {
        showToast(
          mpu
            ? 'Signa HandSense siap. Pelacakan lima jari dan orientasi 3D aktif.'
            : 'Signa HandSense siap. Pelacakan lima jari aktif.',
          'sukses'
        );
      },
      onUnexpectedDisconnect: () => {
        sourceRef.current = null;
        setSource(null);
        frameRef.current = null;
        featuresRef.current = null;
        mpuRef.current = false;
        aiInferenceMsRef.current = 0;
        activeEngineStatusRef.current = resolveActiveEngine(
          dataRef.current.set.engineMode,
          aiEngineRef.current.isReady ? aiEngineRef.current.meta : null,
          false,
          Boolean(dataRef.current.kal.qM),
          dataRef.current.set.pakaiMPU
        );
        resetDetection();
        showToast('Perangkat Signa terputus. Periksa sambungan kabel lalu hubungkan kembali.', 'error', 6000);
      },
    });

    if (res === 'unsupported') {
      showToast('Peramban ini belum mendukung koneksi USB langsung. Gunakan Chrome atau Edge.', 'error', 5000);
      return;
    }
    if (res === 'busy') {
      showToast('Perangkat sedang digunakan aplikasi lain. Tutup aplikasi terkait lalu coba lagi.', 'error', 6000);
      return;
    }
    if (res === 'connected') {
      if (demoTimerRef.current) {
        window.clearInterval(demoTimerRef.current);
        demoTimerRef.current = null;
      }
      sourceRef.current = 'serial';
      setSource('serial');
      qRef.current = null;
      resetDetection();
    }
  }, [receiveFrame, resetDetection, showToast]);

  const startDemo = useCallback(async () => {
    await disconnect(true);
    sourceRef.current = 'demo';
    setSource('demo');
    qRef.current = null;
    resetDetection();

    if (!isCalibrationComplete(dataRef.current.kal)) {
      persist((prev) => ({
        ...prev,
        kal: {
          ...prev.kal,
          buka: [1200, 1200, 1200, 1200, 1200],
          kepal: [3000, 3000, 3000, 3000, 3000],
          roll0: 0,
          pitch0: 0,
          qM: prev.kal.qM ?? [1, 0, 0, 0],
        },
      }));
      showToast('Simulasi aktif dengan profil bawaan. Pilih preset gestur atau geser slider.', 'info', 4200);
    } else if (!dataRef.current.kal.qM) {
      persist((prev) => ({
        ...prev,
        kal: {
          ...prev.kal,
          qM: [1, 0, 0, 0],
        },
      }));
    }

    let prevRoll = demoRef.current.roll;
    let prevPitch = demoRef.current.pitch;
    let prevWave = demoRef.current.lambai;
    let prevVRoll = 0;
    let prevVPitch = 0;
    let prevVWave = 0;

    demoTimerRef.current = window.setInterval(() => {
      const d = demoRef.current;
      const raw = d.jari.map((p) => 1200 + p * 18 + (Math.random() - 0.5) * 16);
      const dRoll = d.roll - prevRoll;
      const dPitch = d.pitch - prevPitch;
      const dWave = d.lambai - prevWave;
      const gerak = (Math.abs(dRoll) + Math.abs(dPitch) + Math.abs(dWave)) * 50 + Math.random() * 2;
      const vRoll = dRoll * 50;
      const vPitch = dPitch * 50;
      const vWave = dWave * 50;
      const ax = clamp((vWave - prevVWave) / 1500, -1.5, 1.5);
      const ay = clamp((vRoll - prevVRoll) / 1500, -1.5, 1.5);
      const az = clamp((vPitch - prevVPitch) / 1500, -1.5, 1.5);
      prevRoll = d.roll;
      prevPitch = d.pitch;
      prevWave = d.lambai;
      prevVRoll = vRoll;
      prevVPitch = vPitch;
      prevVWave = vWave;
      const k = Math.PI / 180;
      const quat = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(d.pitch * k, d.roll * k, -d.lambai * k, 'XYZ')
      );
      receiveFrame({
        raw,
        r: d.roll,
        p: d.pitch,
        g: gerak,
        mpu: true,
        q: [quat.w, quat.x, quat.y, quat.z],
        a: [ax, ay, az],
      });
    }, 20);
  }, [disconnect, persist, receiveFrame, resetDetection, showToast]);

  // Cleanup timers on unmount
  useEffect(() => {
    return () => {
      if (demoTimerRef.current) window.clearInterval(demoTimerRef.current);
      if (clauseTimerRef.current !== null) window.clearTimeout(clauseTimerRef.current);
      speechQueue.clear();
      serialRef.current.disconnect();
    };
  }, []);

  // Hardware USB disconnect listener
  useEffect(() => {
    if (!isWebSerialSupported()) return;
    const serialApi = (navigator as unknown as {
      serial: {
        addEventListener: (ev: string, fn: (e: { target: unknown }) => void) => void;
        removeEventListener: (ev: string, fn: (e: { target: unknown }) => void) => void;
      };
    }).serial;
    const onDisconnect = (e: { target: unknown }) => {
      if (serialRef.current.currentPort && e.target === serialRef.current.currentPort) {
        disconnect(true);
      }
    };
    serialApi.addEventListener('disconnect', onDisconnect);
    return () => serialApi.removeEventListener('disconnect', onDisconnect);
  }, [disconnect]);

  // Escape key closes or cancels overlay
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && overlay.open) {
        if (busyRef.current) cancelRef.current = true;
        else setOverlay(EMPTY_OVERLAY);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [overlay.open]);

  //  PROCEDURE ENGINE (Countdown, Collect, Calibration, Recording)
  const checkCancelled = () => {
    if (cancelRef.current) throw new Error('batal');
  };

  const canStartProcedure = useCallback(
    (needCalibration: boolean): boolean => {
      if (!sourceRef.current) {
        showToast('Hubungkan perangkat atau aktifkan mode simulasi dulu di halaman Live.', 'error');
        setActiveTab('live');
        return false;
      }
      if (needCalibration && !isCalibrationComplete(dataRef.current.kal)) {
        showToast('Lakukan kalibrasi rentang jari dulu di halaman Kalibrasi.', 'error');
        setActiveTab('kalibrasi');
        return false;
      }
      if (performance.now() - lastFrameAtRef.current > 1500) {
        showToast('Data perangkat belum masuk. Lepas lalu sambungkan kembali perangkat Signa.', 'error', 5000);
        return false;
      }
      return true;
    },
    [showToast]
  );

  const runTask = useCallback(
    async (fn: () => Promise<void>) => {
      if (busyRef.current) return;
      busyRef.current = true;
      cancelRef.current = false;
      try {
        await fn();
      } catch (e) {
        setOverlay(EMPTY_OVERLAY);
        const msg = e instanceof Error ? e.message : 'Terjadi kesalahan.';
        if (msg === 'batal') showToast('Prosedur dibatalkan.', 'info');
        else showToast(msg, 'error', 6000);
      } finally {
        recordBufferRef.current = null;
        busyRef.current = false;
        resetDetection();
      }
    },
    [resetDetection, showToast]
  );

  const countdown = async (langkah: string, judul: string, info: string, seconds = 3) => {
    for (let s = seconds; s >= 1; s--) {
      setOverlay({
        open: true,
        langkah,
        judul,
        angka: s,
        info,
        progres: false,
        progresPct: 0,
        ok: false,
        batal: true,
      });
      playBeep(600, 90);
      await wait(1000);
      checkCancelled();
    }
  };

  const collectFrames = async (
    ms: number,
    langkah: string,
    judulSekarang: string,
    info: string
  ): Promise<RawFrame[]> => {
    setOverlay({
      open: true,
      langkah,
      judul: judulSekarang,
      angka: 'Sekarang!',
      info,
      progres: true,
      progresPct: 0,
      ok: false,
      batal: true,
    });
    playBeep(1000, 200);
    recordBufferRef.current = [];
    const t0 = performance.now();
    while (performance.now() - t0 < ms) {
      const pct = Math.min(100, ((performance.now() - t0) * 100) / ms);
      setOverlay((prev) => ({ ...prev, progresPct: pct }));
      await wait(40);
      checkCancelled();
    }
    setOverlay((prev) => ({ ...prev, progresPct: 100 }));
    const collected = recordBufferRef.current;
    recordBufferRef.current = null;
    return collected;
  };

  const runGyroCalibration = useCallback(() => {
    if (!canStartProcedure(false)) return;
    setActiveCalStep('gyro');
    runTask(async () => {
      const langkah = 'KALIBRASI 01 · POSISI AWAL';
      const info = 'Letakkan tangan mendatar. Jangan bergerak sampai prosedur selesai.';
      speakText('Diamkan tangan', dataRef.current.set, voicesRef.current, true);
      await countdown(langkah, 'Diamkan tangan', info);
      setOverlay({
        open: true,
        langkah,
        judul: 'Menyelaraskan orientasi',
        angka: 'Tahan',
        info,
        progres: false,
        progresPct: 0,
        ok: false,
        batal: true,
      });

      let reply: SerialInfoGyro;
      if (sourceRef.current === 'demo') {
        await wait(1200);
        reply = { info: 'gyro', ok: 1, mpu: 1 };
      } else {
        let got: SerialInfoGyro | null = null;
        gyroReplyResolverRef.current = (d) => {
          got = d;
        };
        try {
          await serialRef.current.sendZeroGyroCommand();
          const tStart = performance.now();
          while (!got) {
            if (performance.now() - tStart > 8000) {
              throw new Error('Perangkat belum merespons. Lepas lalu sambungkan kembali perangkat Signa.');
            }
            await wait(100);
            checkCancelled();
          }
          reply = got;
        } finally {
          gyroReplyResolverRef.current = null;
        }
      }

      if (!reply.mpu) {
        throw new Error('Data orientasi belum terbaca. Pastikan perangkat tersambung stabil lalu coba lagi.');
      }
      if (!reply.ok) {
        throw new Error('Tangan masih bergerak. Diamkan tangan sejenak lalu ulangi kalibrasi.');
      }

      const frames = await collectFrames(1000, langkah, 'Tahan posisi ini', info);
      if (frames.length < 5) {
        throw new Error('Data perangkat belum masuk. Periksa sambungan Signa HandSense.');
      }
      const avg = averageRawFrames(frames);
      persist((prev) => ({
        ...prev,
        kal: { ...prev.kal, roll0: avg.roll, pitch0: avg.pitch },
      }));
      playBeep(1300, 160);
      setOverlay(EMPTY_OVERLAY);
      setGyroCalDoneThisSession(true);
      setActiveCalStep('arah');
      showToast('Kalibrasi posisi awal selesai.', 'sukses');
      speakText('Kalibrasi posisi awal selesai', dataRef.current.set, voicesRef.current, true);
    });
  }, [canStartProcedure, persist, runTask, showToast]);

  const runAxisCalibration = useCallback(() => {
    if (!canStartProcedure(false)) return;
    if (
      dataRef.current.kal.qM &&
      dataRef.current.set.lockOrientationQM &&
      !window.confirm(
        'Orientasi 3 sumbu sudah terkunci agar hasil AI tetap stabil. Yakin ingin mengkalibrasi ulang orientasi fisik?'
      )
    ) {
      return;
    }
    setActiveCalStep('arah');
    runTask(async () => {
      const poses: Array<[string, string]> = [
        ['Angkat tangan tegak', 'Jari ke atas, telapak menghadap depan seperti menyapa.'],
        ['Miringkan ke KANAN', 'Dari posisi tegak, miringkan tangan ke kanan sekitar 45 derajat, lalu tahan.'],
        ['Tekuk ke DEPAN', 'Kembali tegak, lalu tekuk pergelangan menjauhi badan sekitar 45 derajat.'],
      ];
      const results: Array<[number, number, number, number]> = [];
      for (let i = 0; i < poses.length; i++) {
        const langkah = `KALIBRASI 02 · POSISI ${i + 1} DARI 3`;
        speakText(poses[i][0], dataRef.current.set, voicesRef.current, true);
        await countdown(langkah, poses[i][0], poses[i][1]);
        const frames = await collectFrames(1200, langkah, 'Tahan posisi ini', poses[i][1]);
        results.push(averageQuat(frames));
        playBeep(1300, 120);
      }

      const right = rotationAxisBetween(results[0], results[1], 'miring ke kanan');
      const forward = rotationAxisBetween(results[0], results[2], 'tekuk ke depan');
      if (Math.abs(right.dot(forward)) > 0.75) {
        throw new Error('Arah miring dan arah tekuk terlalu mirip. Ulangi dengan gerakan yang jelas.');
      }
      const z = right.negate();
      const x = forward.negate();
      x.addScaledVector(z, -x.dot(z)).normalize();
      const y = new THREE.Vector3().crossVectors(z, x);
      const mapQ = new THREE.Quaternion().setFromRotationMatrix(
        new THREE.Matrix4().makeBasis(x, y, z).transpose()
      );
      persist((prev) => ({
        ...prev,
        kal: { ...prev.kal, qM: [mapQ.w, mapQ.x, mapQ.y, mapQ.z] },
      }));
      qRef.current = results[0];
      setOverlay(EMPTY_OVERLAY);
      setActiveCalStep('buka');
      showToast('Kalibrasi orientasi tiga sumbu selesai.', 'sukses');
      speakText('Kalibrasi orientasi selesai', dataRef.current.set, voicesRef.current, true);
    });
  }, [canStartProcedure, persist, runTask, showToast]);

  const runFingerCalibration = useCallback(
    (kind: 'buka' | 'kepal') => {
      if (!canStartProcedure(false)) return;
      setActiveCalStep(kind);
      runTask(async () => {
        const isOpen = kind === 'buka';
        const judul = isOpen ? 'Buka tangan, luruskan semua jari' : 'Kepalkan tangan penuh';
        const langkah = isOpen ? 'KALIBRASI 03 · TANGAN TERBUKA' : 'KALIBRASI 04 · TANGAN MENGEPAL';
        const info = isOpen
          ? 'Luruskan kelima jari dan letakkan tangan mendatar.'
          : 'Tekuk kelima jari hingga mengepal mantap lalu tahan.';
        speakText(judul, dataRef.current.set, voicesRef.current, true);
        await countdown(langkah, judul, info);
        const frames = await collectFrames(CAL_MS, langkah, 'Tahan posisi ini', info);
        if (frames.length < 10) {
          throw new Error('Data perangkat terlalu sedikit. Periksa sambungan Signa HandSense.');
        }
        const avg = averageRawFrames(frames);
        persist((prev) => ({
          ...prev,
          kal: isOpen
            ? { ...prev.kal, buka: avg.raw, roll0: avg.roll, pitch0: avg.pitch }
            : { ...prev.kal, kepal: avg.raw },
        }));
        playBeep(1300, 160);
        setOverlay(EMPTY_OVERLAY);
        if (isOpen) {
          setActiveCalStep('kepal');
          showToast('Rentang tangan terbuka tersimpan. Lanjutkan ke tangan mengepal.', 'sukses');
        } else {
          showToast('Kalibrasi rentang lima jari selesai.', 'sukses');
          speakText('Kalibrasi selesai', dataRef.current.set, voicesRef.current, true);
        }
      });
    },
    [canStartProcedure, persist, runTask, showToast]
  );

  const runSweepFingerCalibration = useCallback(() => {
    if (!canStartProcedure(false)) return;
    setActiveCalStep('buka');
    runTask(async () => {
      const langkah = 'KALIBRASI CEPAT · SAPUAN BUKA–KEPAL';
      const info =
        'Mulai dengan tangan TERBUKA penuh, lalu buka dan kepalkan kelima jari secara mantap 2–3 kali.';
      speakText('Siapkan tangan terbuka, lalu buka dan kepalkan tiga kali', dataRef.current.set, voicesRef.current, true);
      await countdown(langkah, 'Siapkan tangan terbuka penuh', info, 3);
      const frames = await collectFrames(
        3500,
        langkah,
        'Buka dan kepalkan 2–3 kali',
        'Luruskan penuh lalu kepalkan mantap secara bergantian.'
      );
      const bounds = computeSweepCalibrationBounds(frames);
      persist((prev) => ({
        ...prev,
        kal: {
          ...prev.kal,
          buka: bounds.buka,
          kepal: bounds.kepal,
          roll0: bounds.roll,
          pitch0: bounds.pitch,
        },
        kalProfilAktif: '',
      }));
      playBeep(1300, 180);
      setOverlay(EMPTY_OVERLAY);
      setActiveCalStep('kepal');
      showToast('Kalibrasi sapuan buka–kepal otomatis tersimpan.', 'sukses');
      speakText('Kalibrasi jari selesai', dataRef.current.set, voicesRef.current, true);
    });
  }, [canStartProcedure, persist, runTask, showToast]);

  const saveCalibrationProfile = useCallback(
    (nama: string) => {
      const clean = nama.trim();
      if (!clean) {
        showToast('Isi nama profil pemakai terlebih dahulu.', 'error');
        return;
      }
      if (!isCalibrationComplete(dataRef.current.kal)) {
        showToast('Selesaikan kalibrasi rentang jari dulu sebelum menyimpan profil.', 'error');
        return;
      }
      const existing = (dataRef.current.kalProfil || []).find(
        (p) => p.nama.toLowerCase() === clean.toLowerCase()
      );
      const entry: CalibrationProfile = {
        id: existing ? existing.id : 'cal_' + Date.now().toString(36) + Math.random().toString(36).slice(2, 5),
        nama: clean,
        kal: {
          buka: dataRef.current.kal.buka ? [...dataRef.current.kal.buka] : null,
          kepal: dataRef.current.kal.kepal ? [...dataRef.current.kal.kepal] : null,
          roll0: dataRef.current.kal.roll0,
          pitch0: dataRef.current.kal.pitch0,
          qM: dataRef.current.kal.qM
            ? ([...dataRef.current.kal.qM] as [number, number, number, number])
            : null,
        },
        updatedAt: new Date().toISOString(),
      };
      persist((prev) => {
        const list = [...(prev.kalProfil || [])];
        const idx = list.findIndex((p) => p.id === entry.id);
        if (idx >= 0) list[idx] = entry;
        else list.push(entry);
        return { ...prev, kalProfil: list, kalProfilAktif: entry.id };
      });
      showToast(`Profil kalibrasi "${clean}" tersimpan.`, 'sukses');
    },
    [persist, showToast]
  );

  const applyCalibrationProfile = useCallback(
    (id: string) => {
      const target = (dataRef.current.kalProfil || []).find((p) => p.id === id);
      if (!target) return;
      persist((prev) => ({
        ...prev,
        kal: {
          ...prev.kal,
          buka: target.kal.buka ? [...target.kal.buka] : prev.kal.buka,
          kepal: target.kal.kepal ? [...target.kal.kepal] : prev.kal.kepal,
          roll0: target.kal.roll0,
          pitch0: target.kal.pitch0,
          // Pertahankan qM terkunci bila profil tidak menyimpan qM
          qM: target.kal.qM
            ? ([...target.kal.qM] as [number, number, number, number])
            : prev.kal.qM,
        },
        kalProfilAktif: target.id,
      }));
      resetDetection();
      showToast(`Profil kalibrasi "${target.nama}" aktif.`, 'sukses');
    },
    [persist, resetDetection, showToast]
  );

  const deleteCalibrationProfile = useCallback(
    (id: string) => {
      const target = (dataRef.current.kalProfil || []).find((p) => p.id === id);
      if (!target) return;
      if (!window.confirm(`Hapus profil kalibrasi "${target.nama}"?`)) return;
      persist((prev) => ({
        ...prev,
        kalProfil: (prev.kalProfil || []).filter((p) => p.id !== id),
        kalProfilAktif: prev.kalProfilAktif === id ? '' : prev.kalProfilAktif,
      }));
      showToast(`Profil "${target.nama}" dihapus.`, 'info');
    },
    [persist, showToast]
  );

  const applyModelReferenceQM = useCallback(() => {
    const refQ = aiEngineRef.current.meta?.referenceQM;
    if (!refQ) {
      showToast('Model AI aktif belum memiliki orientasi referensi.', 'info');
      return;
    }
    persist((prev) => ({
      ...prev,
      kal: { ...prev.kal, qM: [...refQ] as [number, number, number, number] },
    }));
    resetDetection();
    showToast('Orientasi 3 sumbu diselaraskan dengan referensi model AI.', 'sukses');
  }, [persist, resetDetection, showToast]);

  const recordGesture = useCallback(
    (nama: string, ucapan: string, replaceId?: string) => {
      if (!canStartProcedure(true)) return;
      runTask(async () => {
        const summaries: Features[] = [];
        const rawClips: RawFrame[][] = [];
        speakText(`Rekam ${nama}`, dataRef.current.set, voicesRef.current, true);

        for (let u = 0; u < RECORD_REPS; u++) {
          const langkah = `MEREKAM "${nama}" · PERAGAAN ${u + 1} DARI ${RECORD_REPS}`;
          await countdown(
            langkah,
            'Siapkan tanganmu',
            'Mulai dari posisi diam. Saat "Sekarang!" muncul, peragakan satu kali lalu diam kembali.',
            u === 0 ? 3 : 2
          );
          const frames = await collectFrames(RECORD_MS, langkah, 'Peragakan gestur', '');
          if (frames.length < 8) {
            throw new Error('Data perangkat terlalu sedikit. Periksa sambungan Signa HandSense.');
          }
          const cur = dataRef.current;
          summaries.push(averageFeatures(frames.map((fr) => extractFeatures(fr, cur.kal, cur.set))));
          rawClips.push(frames);
          playBeep(1300, 120);
          if (u < RECORD_REPS - 1) {
            setOverlay({
              open: true,
              langkah,
              judul: 'Istirahat sebentar',
              angka: '',
              info: 'Kembalikan tangan ke posisi santai untuk peragaan berikutnya.',
              progres: false,
              progresPct: 0,
              ok: false,
              batal: true,
            });
            await wait(750);
            checkCancelled();
          }
        }

        const avg = averageFeatures(summaries);
        const entry: GestureEntry = {
          id: replaceId || makeGestureId(),
          nama,
          ucapan,
          jari: [],
          tolJari: [],
          roll: Math.round(avg.roll),
          pitch: Math.round(avg.pitch),
          tolSudut: TOL_SUDUT_MIN,
          gerak: Math.round(avg.gerak),
          tolGerak: TOL_GERAK_MIN,
          pakaiMPU: mpuRef.current,
          sampelStatis: summaries.map((h) => ({
            jari: h.jari.map((v) => Math.round(v * 10) / 10),
            roll: Math.round(h.roll * 10) / 10,
            pitch: Math.round(h.pitch * 10) / 10,
            gerak: Math.round(h.gerak * 10) / 10,
            sumbu: h.sumbu
              ? ([
                  Math.round(h.sumbu[0] * 10) / 10,
                  Math.round(h.sumbu[1] * 10) / 10,
                  Math.round(h.sumbu[2] * 10) / 10,
                ] as [number, number, number])
              : null,
          })),
        };

        for (let i = 0; i < 5; i++) {
          const vals = summaries.map((h) => h.jari[i]);
          const spread = Math.max(...vals) - Math.min(...vals);
          entry.jari.push(Math.round(avg.jari[i]));
          entry.tolJari.push(Math.round(Math.max(TOL_JARI_MIN, spread / 2 + MARGIN_JARI)));
        }

        let angleSpread = 0;
        summaries.forEach((h) => {
          angleSpread = Math.max(
            angleSpread,
            Math.abs(wrap180(h.roll - avg.roll)),
            Math.abs(h.pitch - avg.pitch)
          );
        });
        entry.tolSudut = Math.round(Math.max(TOL_SUDUT_MIN, angleSpread + MARGIN_SUDUT));

        const moves = summaries.map((h) => h.gerak);
        entry.tolGerak = Math.round(
          Math.max(TOL_GERAK_MIN, (Math.max(...moves) - Math.min(...moves)) / 2 + MARGIN_GERAK)
        );

        if (mpuRef.current && summaries.every((h) => !!h.sumbu)) {
          entry.sumbu = avg.sumbu!.map(Math.round);
          entry.tolSumbu = [0, 1, 2].map((i) => {
            const vals = summaries.map((h) => h.sumbu![i]);
            return Math.round(Math.max(35, (Math.max(...vals) - Math.min(...vals)) / 2 + 25));
          });
        }

        const cur = dataRef.current;
        if (mpuRef.current) attachDynamicTemplate(entry, rawClips, cur.kal, cur.set, dtSecRef.current);

        persist((prev) => {
          const idx = prev.kamus.findIndex((x) => x.id === entry.id);
          const nextKamus = [...prev.kamus];
          if (idx >= 0) nextKamus[idx] = entry;
          else nextKamus.push(entry);
          return { ...prev, kamus: nextKamus };
        });

        const updated = dataRef.current;
        const similar =
          entry.dinamis && entry.jalur && entry.awal
            ? matchDynamicGesture(
                entry.jalur,
                { jari: entry.jari, roll: entry.awal.roll, pitch: entry.awal.pitch, gerak: 0, sumbu: null },
                updated.kamus,
                updated.set,
                entry.id
              ).cocok
            : matchStaticGesture(avg, updated.kamus, mpuRef.current, updated.set, entry.id).cocok;

        const info = similar
          ? `Perhatian: gestur ini mirip dengan "${similar.nama}". Bedakan lekuk jari atau arah tangan agar tidak tertukar.`
          : 'Gestur siap dikenali. Peragakan langsung untuk melihat hasil terjemahan.';

        setOverlay({
          open: true,
          langkah: 'TERSIMPAN',
          judul: `"${nama}" ditambahkan ke kamus`,
          angka: '',
          info,
          progres: false,
          progresPct: 0,
          ok: true,
          batal: false,
        });
        speakText(ucapan || nama, updated.set, voicesRef.current, true);
      });
    },
    [canStartProcedure, persist, runTask]
  );

  const deleteGesture = useCallback(
    (id: string) => {
      const target = dataRef.current.kamus.find((g) => g.id === id);
      if (!target) return;
      if (!window.confirm(`Hapus gestur "${target.nama}" dari kamus?`)) return;
      persist((prev) => ({ ...prev, kamus: prev.kamus.filter((x) => x.id !== id) }));
      resetDetection();
      showToast(`Gestur "${target.nama}" dihapus.`, 'info');
    },
    [persist, resetDetection, showToast]
  );

  const loadSampleGestures = useCallback(() => {
    const samples = createSampleGestures();
    persist((prev) => ({ ...prev, kamus: [...prev.kamus, ...samples] }));
    showToast('5 gestur contoh dimuat. Aktifkan Simulasi untuk langsung mengujinya.', 'sukses', 4500);
  }, [persist, showToast]);

  const exportDictionary = useCallback(() => {
    exportDictionaryJson(dataRef.current);
    showToast('Kamus diekspor ke kamus-bisindo.json.', 'sukses');
  }, [showToast]);

  const importDictionaryFile = useCallback(
    (file: File) => {
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const { kamus, kal } = parseImportedDictionary(String(reader.result || ''));
          if (!window.confirm(`Ganti kamus sekarang dengan ${kamus.length} gestur dari file?`)) return;
          const useKal =
            kal && window.confirm('File ini juga berisi profil kalibrasi. Gunakan kalibrasi dari file?');
          persist((prev) => ({
            ...prev,
            kamus,
            kal: useKal && kal ? kal : prev.kal,
          }));
          resetDetection();
          showToast(`${kamus.length} gestur dimuat dari file.`, 'sukses');
        } catch {
          showToast('File tidak dapat dibaca. Pastikan file berasal dari fitur ekspor Signa.', 'error', 5000);
        }
      };
      reader.readAsText(file);
    },
    [persist, resetDetection, showToast]
  );

  const alignDirection = useCallback(() => {
    if (!frameRef.current || !frameRef.current.q) {
      showToast('Belum ada data orientasi aktif dari perangkat.', 'error');
      return;
    }
    qRef.current = [...frameRef.current.q] as [number, number, number, number];
    showToast('Arah diluruskan. Posisi tangan sekarang dijadikan titik tegak.', 'sukses');
  }, [showToast]);

  const updateDemo = useCallback((patch: Partial<DemoState>, presetId: string | null = null) => {
    setActivePresetId(presetId);
    setDemo((prev) => {
      const next = { ...prev, ...patch };
      demoRef.current = next;
      return next;
    });
  }, []);

  const updateSettings = useCallback(
    (patch: Partial<SettingsData>) => {
      persist((prev) => ({ ...prev, set: { ...prev.set, ...patch } }));
      resetDetection();
    },
    [persist, resetDetection]
  );

  const activateAiModel = useCallback(
    async (onnxBytes: ArrayBuffer, meta: SignaModelMeta) => {
      const opId = ++modelOpSeqRef.current;
      const engine = aiEngineRef.current;
      await engine.load(onnxBytes, meta);
      if (opId !== modelOpSeqRef.current) return;
      const validMeta = engine.meta;
      if (!validMeta) {
        throw new Error('Model AI gagal diaktifkan.');
      }
      try {
        await saveActiveModel(onnxBytes, validMeta);
      } catch (saveErr) {
        if (opId === modelOpSeqRef.current) {
          await engine.dispose();
          setAiModelMeta(null);
          aiInferenceMsRef.current = 0;
          setAiInferenceMs(0);
          activeEngineStatusRef.current = 'tahap1';
          setActiveEngineStatus('tahap1');
          resetDetection();
        }
        throw saveErr;
      }
      if (opId !== modelOpSeqRef.current) return;
      setAiModelMeta(validMeta);
      aiInferenceMsRef.current = 0;
      setAiInferenceMs(0);
      const hasLiveOrientation = Boolean(frameRef.current?.mpu && frameRef.current?.q);
      const hasEffectiveQM = Boolean(
        dataRef.current.kal.qM ||
          (dataRef.current.set.useModelReferenceQM && validMeta.referenceQM)
      );
      const nextStatus = resolveActiveEngine(
        dataRef.current.set.engineMode,
        validMeta,
        hasLiveOrientation,
        hasEffectiveQM,
        dataRef.current.set.pakaiMPU
      );
      activeEngineStatusRef.current = nextStatus;
      setActiveEngineStatus(nextStatus);
      resetDetection();
    },
    [resetDetection]
  );

  const clearAiModel = useCallback(async () => {
    const opId = ++modelOpSeqRef.current;
    await aiEngineRef.current.dispose();
    if (opId === modelOpSeqRef.current) {
      setAiModelMeta(null);
      aiInferenceMsRef.current = 0;
      setAiInferenceMs(0);
      activeEngineStatusRef.current = 'tahap1';
      setActiveEngineStatus('tahap1');
      resetDetection();
    }
    await clearActiveModel();
  }, [resetDetection]);

  const captureTrainingTake = useCallback(
    async (opts: {
      durationMs: number;
      langkah: string;
      judul: string;
      info: string;
      countdownSec?: number;
      requireOrientation?: boolean;
    }): Promise<CompactFrame[] | null> => {
      if (busyRef.current) return null;
      if (!canStartProcedure(true)) return null;
      const requireOrient = opts.requireOrientation ?? mpuRef.current;
      if (requireOrient) {
        if (!mpuRef.current || !frameRef.current?.q) {
          showToast(
            'Data orientasi tiga dimensi belum aktif. Pastikan perangkat mengirim data orientasi.',
            'error',
            5000
          );
          return null;
        }
        if (!dataRef.current.kal.qM) {
          showToast(
            'Lakukan kalibrasi orientasi tiga sumbu terlebih dahulu di halaman Kalibrasi.',
            'error',
            5000
          );
          setActiveTab('kalibrasi');
          return null;
        }
      }

      busyRef.current = true;
      cancelRef.current = false;
      try {
        const countSec = opts.countdownSec ?? 3;
        if (countSec > 0) {
          await countdown(opts.langkah, opts.judul, opts.info, countSec);
        }
        setOverlay({
          open: true,
          langkah: opts.langkah,
          judul: opts.judul,
          angka: 'Sekarang!',
          info: opts.info,
          progres: true,
          progresPct: 0,
          ok: false,
          batal: true,
        });
        playBeep(1000, 200);
        compactRecordBufferRef.current = { t0: -1, frames: [] };
        const t0 = performance.now();
        while (performance.now() - t0 < opts.durationMs) {
          const pct = Math.min(100, ((performance.now() - t0) * 100) / opts.durationMs);
          setOverlay((prev) => ({ ...prev, progresPct: pct }));
          await wait(40);
          checkCancelled();
        }
        setOverlay((prev) => ({ ...prev, progresPct: 100 }));
        const collected = compactRecordBufferRef.current?.frames ?? [];
        compactRecordBufferRef.current = null;
        playBeep(1300, 120);
        setOverlay(EMPTY_OVERLAY);
        return collected;
      } catch (e) {
        setOverlay(EMPTY_OVERLAY);
        const msg = e instanceof Error ? e.message : 'Terjadi kesalahan saat merekam data latih.';
        if (msg === 'batal') showToast('Perekaman dibatalkan.', 'info');
        else showToast(msg, 'error', 6000);
        return null;
      } finally {
        compactRecordBufferRef.current = null;
        recordBufferRef.current = null;
        busyRef.current = false;
        resetDetection();
      }
    },
    [canStartProcedure, resetDetection, showToast]
  );

  const resetAllData = useCallback(() => {
    if (
      !window.confirm(
        'Hapus seluruh profil kalibrasi, kamus gestur, dan pengaturan? Data yang dihapus tidak dapat dikembalikan.'
      )
    ) {
      return;
    }
    clearPersistedData();
    window.location.reload();
  }, []);

  const speakSentence = useCallback(() => {
    clearPendingClause();
    if (!sentence.length) {
      showToast('Kalimat masih kosong.', 'info');
      return;
    }
    speakText(sentence.join(' '), dataRef.current.set, voicesRef.current, true);
  }, [clearPendingClause, sentence, showToast]);

  const speakCustom = useCallback((text: string) => {
    speakText(text, dataRef.current.set, voicesRef.current, true);
  }, []);

  const removeLastWord = useCallback(() => {
    if (pendingClauseRef.current.length > 0) pendingClauseRef.current.pop();
    setSentence((prev) => prev.slice(0, -1));
  }, []);

  const clearSentence = useCallback(() => {
    clearPendingClause();
    speechQueue.clear();
    setSentence([]);
    setRecognizedWord('');
    setRecognizedId(null);
    resetDetection();
  }, [clearPendingClause, resetDetection]);

  const getLive3DRefs = useCallback(
    () => ({
      frame: frameRef.current,
      features: featuresRef.current,
      mpuAvailable: mpuRef.current,
      qMap: dataRef.current.kal.qM,
      qRef: qRef.current,
      setQRef: (q: [number, number, number, number]) => {
        qRef.current = q;
      },
    }),
    []
  );

  return (
    <SignaContext.Provider
      value={{
        activeTab,
        setActiveTab,
        source,
        webSerialSupported,
        data,
        calibrationDone,
        gyroCalDoneThisSession,
        liveFrame,
        liveFeatures,
        mpuAvailable,
        liveHz,
        isTransitioning,
        topCandidates,
        recognizedWord,
        recognizedId,
        matchHint,
        sentence,
        recognitionPulseAt,
        aiModelMeta,
        activeEngineStatus,
        aiInferenceMs,
        activateAiModel,
        clearAiModel,
        captureTrainingTake,
        view3DMode,
        setView3DMode,
        showAxes,
        setShowAxes,
        showTrackingNodes,
        setShowTrackingNodes,
        activeCalStep,
        setActiveCalStep,
        previewPose,
        setPreviewPose,
        resetCameraNonce,
        triggerResetCamera: () => setResetCameraNonce((n) => n + 1),
        getLive3DRefs,
        demo,
        activePresetId,
        updateDemo,
        connectSerial,
        startDemo,
        disconnect,
        alignDirection,
        runGyroCalibration,
        runAxisCalibration,
        runFingerCalibration,
        runSweepFingerCalibration,
        saveCalibrationProfile,
        applyCalibrationProfile,
        deleteCalibrationProfile,
        applyModelReferenceQM,
        recordGesture,
        deleteGesture,
        loadSampleGestures,
        exportDictionary,
        importDictionaryFile,
        voices,
        speakSentence,
        speakCustom,
        removeLastWord,
        clearSentence,
        updateSettings,
        resetAllData,
        overlay,
        cancelOverlay: () => {
          cancelRef.current = true;
        },
        closeOverlay: () => setOverlay(EMPTY_OVERLAY),
        toast,
        showToast,
      }}
    >
      {children}
    </SignaContext.Provider>
  );
};

export function useSigna(): SignaContextValue {
  const ctx = useContext(SignaContext);
  if (!ctx) throw new Error('useSigna must be used inside SignaProvider');
  return ctx;
}
