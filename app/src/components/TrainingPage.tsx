import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useSigna } from '../context/SignaContext';
import {
  GestureKind,
  SignaDatasetV1,
  SignaModelMeta,
  SplitMode,
  TRANSITION_LABEL_ID,
  TrainerJobStatus,
  TrainingClip,
  TrainingLabel,
} from '../types/ai';
import { evaluateClipQuality } from '../engine/features19';
import {
  clearAiStorage,
  createEmptyDataset,
  exportDatasetJson,
  loadDataset,
  parseImportedDataset,
  saveDataset,
  validateModelMeta,
} from '../engine/trainingDb';

const TRAINER_BASE_URL = 'http://127.0.0.1:8765';
const TARGET_TRANSITION_WINDOWS = 30;
const TARGET_CLIPS_PER_WORD = 20;
const READY_CLIPS_PER_WORD = 10;

type BridgeStatus = 'checking' | 'online' | 'offline';

interface StagedCandidate {
  onnxBytes: ArrayBuffer;
  meta: SignaModelMeta;
  source: 'bridge' | 'offline';
}

const wait = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms));

function makeLocalId(prefix: string): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID().slice(0, 12)}`;
  }
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function slugifyUser(raw: string): string {
  const clean = raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return clean || 'pengguna-1';
}

function todayCompact(): string {
  const d = new Date();
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${y}${m}${day}`;
}

function buildSessionId(userId: string, seq: number): string {
  return `${slugifyUser(userId)}_s${seq}_${todayCompact()}`;
}

function highestSessionSeqForUser(userId: string, clips: TrainingClip[]): number {
  const slug = slugifyUser(userId);
  const datePart = todayCompact();
  const pattern = new RegExp(`^${slug.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}_s(\\d+)_${datePart}$`);
  let maxSeq = 1;
  for (const clip of clips) {
    const match = clip.sessionId.match(pattern);
    if (match) {
      const n = Number(match[1]);
      if (Number.isFinite(n) && n > maxSeq) maxSeq = n;
    }
  }
  return maxSeq;
}

function formatSplitMode(mode: SplitMode): string {
  if (mode === 'cross-user') return 'Lintas pengguna';
  if (mode === 'cross-session') return 'Lintas sesi';
  return 'Satu sesi';
}

function formatTrainedAt(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString('id-ID', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function isAbortError(err: unknown): boolean {
  if (typeof DOMException !== 'undefined' && err instanceof DOMException) {
    return err.name === 'AbortError';
  }
  return err instanceof Error && err.name === 'AbortError';
}

async function extractBridgeError(res: Response, fallback: string): Promise<string> {
  const text = await res.text().catch(() => '');
  if (!text) return fallback;
  try {
    const parsed = JSON.parse(text) as { detail?: unknown; error?: unknown; message?: unknown };
    if (typeof parsed.detail === 'string' && parsed.detail.trim()) return parsed.detail;
    if (Array.isArray(parsed.detail) && parsed.detail.length > 0) {
      const first = parsed.detail[0] as { msg?: unknown };
      if (typeof first?.msg === 'string' && first.msg.trim()) return first.msg;
    }
    if (typeof parsed.error === 'string' && parsed.error.trim()) return parsed.error;
    if (typeof parsed.message === 'string' && parsed.message.trim()) return parsed.message;
  } catch {
    // Non-JSON error body; fall through to raw text
  }
  return text;
}

function mergeDatasets(base: SignaDatasetV1, incoming: SignaDatasetV1): SignaDatasetV1 {
  const nextLabels: TrainingLabel[] = [...base.labels];
  const labelByName = new Map<string, TrainingLabel>();
  const labelById = new Map<string, TrainingLabel>();

  for (const lbl of nextLabels) {
    labelById.set(lbl.id, lbl);
    labelByName.set(lbl.nama.trim().toLowerCase(), lbl);
  }

  const idRemap = new Map<string, string>();
  for (const inc of incoming.labels) {
    if (inc.id === TRANSITION_LABEL_ID) {
      idRemap.set(inc.id, TRANSITION_LABEL_ID);
      continue;
    }
    const normName = inc.nama.trim().toLowerCase();
    const existingByName = labelByName.get(normName);
    if (existingByName) {
      idRemap.set(inc.id, existingByName.id);
      continue;
    }
    let targetId = inc.id;
    while (labelById.has(targetId)) {
      targetId = makeLocalId('lbl');
    }
    const added: TrainingLabel = targetId === inc.id ? inc : { ...inc, id: targetId };
    nextLabels.push(added);
    labelById.set(added.id, added);
    labelByName.set(normName, added);
    idRemap.set(inc.id, added.id);
  }

  const seenClipIds = new Set(base.clips.map((c) => c.clipId));
  const nextClips: TrainingClip[] = [...base.clips];
  for (const clip of incoming.clips) {
    if (seenClipIds.has(clip.clipId)) continue;
    const mappedLabelId = idRemap.get(clip.labelId) ?? clip.labelId;
    nextClips.push({ ...clip, labelId: mappedLabelId });
    seenClipIds.add(clip.clipId);
  }

  return {
    version: 1,
    featureSchema: base.featureSchema,
    labels: nextLabels,
    clips: nextClips,
  };
}

export const TrainingPage: React.FC = () => {
  const {
    data,
    calibrationDone,
    source,
    setActiveTab,
    aiModelMeta,
    activeEngineStatus,
    aiInferenceMs,
    activateAiModel,
    clearAiModel,
    captureTrainingTake,
    showToast,
  } = useSigna();

  const [dataset, setDataset] = useState<SignaDatasetV1>(() => createEmptyDataset());
  const [dbReady, setDbReady] = useState(false);
  const datasetRef = useRef<SignaDatasetV1>(dataset);
  datasetRef.current = dataset;

  // Profile & session state
  const [userId, setUserId] = useState('pengguna-1');
  const [sessionSeq, setSessionSeq] = useState(1);

  // Add-word form state
  const [newNama, setNewNama] = useState('');
  const [newUcapan, setNewUcapan] = useState('');
  const [newKind, setNewKind] = useState<'statis' | 'dinamis'>('statis');

  // Capture busy state
  const [capturingTarget, setCapturingTarget] = useState<string | null>(null);

  // Local trainer bridge & training job state
  const [bridgeStatus, setBridgeStatus] = useState<BridgeStatus>('checking');
  const [trainJob, setTrainJob] = useState<TrainerJobStatus | null>(null);
  const [isTraining, setIsTraining] = useState(false);
  const pollTimerRef = useRef<number | null>(null);
  const healthAbortRef = useRef<AbortController | null>(null);
  const trainAbortRef = useRef<AbortController | null>(null);
  const persistQueueRef = useRef<Promise<void>>(Promise.resolve());
  const unmountedRef = useRef(false);

  // Offline model import files
  const [offlineOnnxFile, setOfflineOnnxFile] = useState<File | null>(null);
  const [offlineMetaFile, setOfflineMetaFile] = useState<File | null>(null);
  const [isLoadingOffline, setIsLoadingOffline] = useState(false);

  // Staged candidate model waiting for review/activation
  const [candidateModel, setCandidateModel] = useState<StagedCandidate | null>(null);
  const [isActivating, setIsActivating] = useState(false);

  const importDatasetInputRef = useRef<HTMLInputElement | null>(null);
  const onnxInputRef = useRef<HTMLInputElement | null>(null);
  const metaInputRef = useRef<HTMLInputElement | null>(null);

  const orientCalReady = Boolean(data.kal.qM);
  const activeSessionId = useMemo(() => buildSessionId(userId, sessionSeq), [userId, sessionSeq]);

  const persistDataset = useCallback(
    (next: SignaDatasetV1): Promise<void> => {
      datasetRef.current = next;
      if (!unmountedRef.current) {
        setDataset(next);
      }
      const queued = persistQueueRef.current
        .catch(() => {})
        .then(async () => {
          try {
            await saveDataset(next);
          } catch (err) {
            const msg =
              err instanceof Error
                ? err.message
                : 'Gagal menyimpan dataset ke penyimpanan lokal.';
            try {
              const restored = await loadDataset();
              if (!unmountedRef.current) {
                datasetRef.current = restored;
                setDataset(restored);
              }
            } catch {
              // Keep existing state if fallback reload fails
            }
            if (!unmountedRef.current) {
              showToast(msg, 'error', 5000);
            }
          }
        });
      persistQueueRef.current = queued;
      return queued;
    },
    [showToast]
  );

  // Load dataset from IndexedDB on mount
  useEffect(() => {
    let active = true;
    loadDataset()
      .then((loaded) => {
        if (!active) return;
        datasetRef.current = loaded;
        setDataset(loaded);
        setSessionSeq(highestSessionSeqForUser('pengguna-1', loaded.clips));
        setDbReady(true);
      })
      .catch(() => {
        if (!active) return;
        setDbReady(true);
        showToast('Gagal memuat dataset latih dari penyimpanan lokal.', 'error', 4500);
      });
    return () => {
      active = false;
    };
  }, [showToast]);

  // Check local trainer bridge health with 1500 ms AbortController timeout
  const checkBridgeHealth = useCallback(
    async (notify = false) => {
      healthAbortRef.current?.abort();
      const controller = new AbortController();
      healthAbortRef.current = controller;
      setBridgeStatus('checking');
      const timeoutId = window.setTimeout(() => controller.abort(), 1500);
      try {
        const res = await fetch(`${TRAINER_BASE_URL}/health`, {
          method: 'GET',
          signal: controller.signal,
        });
        if (unmountedRef.current || healthAbortRef.current !== controller) return;
        const ok = res.ok;
        setBridgeStatus(ok ? 'online' : 'offline');
        if (notify) {
          showToast(
            ok
              ? 'Trainer lokal aktif dan siap melatih model AI.'
              : 'Trainer lokal belum merespons. Gunakan mode CLI offline atau jalankan layanan lokal.',
            ok ? 'sukses' : 'info'
          );
        }
      } catch {
        if (unmountedRef.current || healthAbortRef.current !== controller) return;
        setBridgeStatus('offline');
        if (notify) {
          showToast('Trainer lokal belum aktif. Kamu tetap bisa melatih lewat CLI offline.', 'info');
        }
      } finally {
        window.clearTimeout(timeoutId);
        if (healthAbortRef.current === controller) {
          healthAbortRef.current = null;
        }
      }
    },
    [showToast]
  );

  useEffect(() => {
    unmountedRef.current = false;
    checkBridgeHealth(false);
    return () => {
      unmountedRef.current = true;
      if (pollTimerRef.current !== null) {
        window.clearTimeout(pollTimerRef.current);
        pollTimerRef.current = null;
      }
      healthAbortRef.current?.abort();
      healthAbortRef.current = null;
      trainAbortRef.current?.abort();
      trainAbortRef.current = null;
    };
  }, [checkBridgeHealth]);

  // Derived dataset statistics
  const knownUsers = useMemo(() => {
    const seen = new Set<string>();
    const list: string[] = [];
    for (const clip of dataset.clips) {
      const u = clip.userId.trim();
      if (u && !seen.has(u)) {
        seen.add(u);
        list.push(u);
      }
    }
    return list;
  }, [dataset.clips]);

  const transitionClips = useMemo(
    () => dataset.clips.filter((c) => c.labelId === TRANSITION_LABEL_ID),
    [dataset.clips]
  );

  const transitionWindows = useMemo(
    () =>
      transitionClips.reduce(
        (total, clip) => total + Math.max(1, Math.round((clip.durationMs || 10000) / 1000)),
        0
      ),
    [transitionClips]
  );

  const wordLabels = useMemo(
    () => dataset.labels.filter((l) => l.id !== TRANSITION_LABEL_ID),
    [dataset.labels]
  );

  const wordStatsMap = useMemo(() => {
    const map = new Map<string, { clips: number; sessions: number; users: number }>();
    const byLabel = new Map<string, TrainingClip[]>();
    for (const clip of dataset.clips) {
      if (clip.labelId === TRANSITION_LABEL_ID) continue;
      const arr = byLabel.get(clip.labelId);
      if (arr) arr.push(clip);
      else byLabel.set(clip.labelId, [clip]);
    }
    for (const label of wordLabels) {
      const clips = byLabel.get(label.id) ?? [];
      map.set(label.id, {
        clips: clips.length,
        sessions: new Set(clips.map((c) => c.sessionId)).size,
        users: new Set(clips.map((c) => c.userId)).size,
      });
    }
    return map;
  }, [dataset.clips, wordLabels]);

  const classesWithDataCount = useMemo(() => {
    let count = 0;
    for (const label of wordLabels) {
      if ((wordStatsMap.get(label.id)?.clips ?? 0) > 0) count++;
    }
    return count;
  }, [wordLabels, wordStatsMap]);

  const handleSelectUserPill = (selectedUser: string) => {
    setUserId(selectedUser);
    setSessionSeq(highestSessionSeqForUser(selectedUser, datasetRef.current.clips));
  };

  const handleNewSession = () => {
    const next = Math.max(sessionSeq, highestSessionSeqForUser(userId, datasetRef.current.clips)) + 1;
    setSessionSeq(next);
    showToast(`Sesi baru dimulai: ${buildSessionId(userId, next)}`, 'info');
  };

  const makeClipRecord = (
    labelId: string,
    frames: TrainingClip['frames'],
    quality: TrainingClip['quality'],
    fallbackDurationMs: number
  ): TrainingClip => {
    const cleanUser = userId.trim() || 'pengguna-1';
    const durationMs =
      frames.length > 1
        ? Math.max(0, Math.round(frames[frames.length - 1].tMs - frames[0].tMs))
        : fallbackDurationMs;
    return {
      clipId: makeLocalId('clip'),
      labelId,
      userId: cleanUser,
      sessionId: activeSessionId,
      recordedAt: new Date().toISOString(),
      qM: data.kal.qM ? ([...data.kal.qM] as [number, number, number, number]) : null,
      durationMs,
      frames,
      quality,
    };
  };

  // Capture 10s negative transition/idle clip
  const handleRecordTransition = async () => {
    if (!dbReady || capturingTarget || isTraining) return;
    setCapturingTarget(TRANSITION_LABEL_ID);
    try {
      const frames = await captureTrainingTake({
        durationMs: 10000,
        langkah: 'Transisi / Diam',
        judul: 'Gerakkan atau diamkan tangan alami',
        info: 'Campur posisi santai, perpindahan cepat, dan gerak non-isyarat.',
        countdownSec: 3,
        requireOrientation: true,
      });
      if (unmountedRef.current || !frames) return;

      const quality = evaluateClipQuality(frames, 'transisi', true);
      if (!quality.ok) {
        showToast(
          quality.issues[0] || 'Kualitas rekaman transisi kurang baik. Ulangi rekaman.',
          'error',
          5000
        );
        return;
      }

      const clip = makeClipRecord(TRANSITION_LABEL_ID, frames, quality, 10000);
      const current = datasetRef.current;
      await persistDataset({
        ...current,
        clips: [...current.clips, clip],
      });
      if (unmountedRef.current) return;
      const approxWindows = Math.max(1, Math.round(clip.durationMs / 1000));
      showToast(
        `Rekaman transisi tersimpan (+${approxWindows} jendela, ${quality.hz} Hz).`,
        'sukses',
        4000
      );
    } finally {
      if (!unmountedRef.current) {
        setCapturingTarget(null);
      }
    }
  };

  // Capture burst or single clips for a word label
  const handleCaptureWord = async (label: TrainingLabel, count: number) => {
    if (!dbReady || capturingTarget || isTraining) return;
    setCapturingTarget(label.id);
    const isStatic = label.kind === 'statis';
    const durationMs = isStatic ? 1200 : 1600;
    const savedClips: TrainingClip[] = [];
    let rejectedCount = 0;

    try {
      for (let u = 0; u < count; u++) {
        if (unmountedRef.current) break;
        const langkah =
          count > 1
            ? `${isStatic ? 'Pose statis' : 'Gerak dinamis'}: "${label.nama}" (${u + 1}/${count})`
            : `${isStatic ? 'Pose statis' : 'Gerak dinamis'}: "${label.nama}"`;
        const judul = isStatic ? `Tahan pose "${label.nama}"` : `Peragakan gerak "${label.nama}"`;
        const info = isStatic
          ? 'Variasikan sedikit posisi dan sudut tangan agar model lebih tangguh.'
          : 'Lakukan satu gerakan utuh yang jelas dari awal hingga akhir.';
        const countdownSec = u === 0 ? (isStatic ? 3 : 2) : 1;

        const frames = await captureTrainingTake({
          durationMs,
          langkah,
          judul,
          info,
          countdownSec,
          requireOrientation: true,
        });

        if (unmountedRef.current || !frames) {
          break;
        }

        const quality = evaluateClipQuality(frames, label.kind, true);
        if (!quality.ok) {
          rejectedCount += 1;
          showToast(
            quality.issues[0] || `Klip ke-${u + 1} ditolak karena kualitas kurang baik.`,
            'error',
            4500
          );
        } else {
          const clip = makeClipRecord(label.id, frames, quality, durationMs);
          savedClips.push(clip);
          const current = datasetRef.current;
          await persistDataset({
            ...current,
            clips: [...current.clips, clip],
          });
          if (unmountedRef.current) break;
        }

        if (u < count - 1) {
          await wait(500);
          if (unmountedRef.current) break;
        }
      }

      if (!unmountedRef.current && savedClips.length > 0) {
        const suffix = rejectedCount > 0 ? ` (${rejectedCount} klip kualitas rendah dilewati)` : '';
        showToast(`${savedClips.length} klip tersimpan untuk "${label.nama}"${suffix}.`, 'sukses', 4200);
      }
    } finally {
      if (!unmountedRef.current) {
        setCapturingTarget(null);
      }
    }
  };

  // Add new word label
  const handleAddWord = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!dbReady || capturingTarget || isTraining) return;
    const cleanName = newNama.trim();
    const cleanSpeech = newUcapan.trim();
    if (!cleanName) {
      showToast('Isi nama kata terlebih dahulu.', 'error');
      return;
    }
    const duplicate = datasetRef.current.labels.some(
      (l) => l.id !== TRANSITION_LABEL_ID && l.nama.trim().toLowerCase() === cleanName.toLowerCase()
    );
    if (duplicate) {
      showToast(`Kata "${cleanName}" sudah ada di dataset latih.`, 'error');
      return;
    }

    const nextLabel: TrainingLabel = {
      id: makeLocalId('lbl'),
      nama: cleanName,
      ucapan: cleanSpeech || cleanName,
      kind: newKind,
    };
    const current = datasetRef.current;
    await persistDataset({
      ...current,
      labels: [...current.labels, nextLabel],
    });
    if (unmountedRef.current) return;
    setNewNama('');
    setNewUcapan('');
    showToast(`Kata "${cleanName}" ditambahkan ke daftar latih.`, 'sukses');
  };

  // Copy non-duplicate words from Stage 1 Kamus
  const handleCopyFromKamus = async () => {
    if (!dbReady || capturingTarget || isTraining) return;
    if (data.kamus.length === 0) {
      showToast('Kamus gestur masih kosong.', 'info');
      return;
    }
    const current = datasetRef.current;
    const existingNames = new Set(
      current.labels
        .filter((l) => l.id !== TRANSITION_LABEL_ID)
        .map((l) => l.nama.trim().toLowerCase())
    );
    const additions: TrainingLabel[] = [];
    for (const g of data.kamus) {
      const key = g.nama.trim().toLowerCase();
      if (!key || existingNames.has(key)) continue;
      existingNames.add(key);
      const kind: GestureKind = g.dinamis ? 'dinamis' : 'statis';
      additions.push({
        id: makeLocalId('lbl'),
        nama: g.nama.trim(),
        ucapan: (g.ucapan || g.nama).trim(),
        kind,
      });
    }

    if (additions.length === 0) {
      showToast('Semua kata dari Kamus sudah ada di dataset latih.', 'info');
      return;
    }

    await persistDataset({
      ...current,
      labels: [...current.labels, ...additions],
    });
    if (!unmountedRef.current) {
      showToast(`${additions.length} kata berhasil disalin dari Kamus.`, 'sukses');
    }
  };

  const handleDeleteWord = async (label: TrainingLabel) => {
    if (!dbReady || capturingTarget || isTraining) return;
    const clipCount = wordStatsMap.get(label.id)?.clips ?? 0;
    const confirmed = window.confirm(
      `Hapus kata "${label.nama}" beserta ${clipCount} klip rekamannya dari dataset latih?`
    );
    if (!confirmed) return;
    const current = datasetRef.current;
    await persistDataset({
      ...current,
      labels: current.labels.filter((l) => l.id !== label.id),
      clips: current.clips.filter((c) => c.labelId !== label.id),
    });
    if (!unmountedRef.current) {
      showToast(`Kata "${label.nama}" dihapus dari dataset latih.`, 'info');
    }
  };

  const handleExportDataset = () => {
    if (!dbReady) return;
    exportDatasetJson(datasetRef.current);
    showToast('Dataset latih diekspor ke berkas JSON.', 'sukses');
  };

  const handleImportDatasetFile = async (file: File) => {
    if (!dbReady || capturingTarget || isTraining) return;
    try {
      const text = await file.text();
      if (unmountedRef.current) return;
      const imported = parseImportedDataset(text);
      const importedWords = imported.labels.filter((l) => l.id !== TRANSITION_LABEL_ID).length;
      if (
        !window.confirm(
          `Impor dataset berisi ${importedWords} kata dan ${imported.clips.length} klip rekaman?`
        )
      ) {
        return;
      }

      const current = datasetRef.current;
      const hasExisting =
        current.clips.length > 0 ||
        current.labels.some((l) => l.id !== TRANSITION_LABEL_ID);

      let nextDataset = imported;
      let actionLabel = 'dimuat menggantikan dataset sebelumnya';
      if (hasExisting) {
        const shouldMerge = window.confirm(
          'Gabungkan ke dataset saat ini? Pilih OK untuk gabungkan, atau Cancel untuk mengganti seluruh dataset.'
        );
        if (shouldMerge) {
          nextDataset = mergeDatasets(current, imported);
          actionLabel = 'digabungkan ke dataset saat ini';
        }
      }

      await persistDataset(nextDataset);
      if (unmountedRef.current) return;
      setSessionSeq(highestSessionSeqForUser(userId, nextDataset.clips));
      showToast(`Dataset berhasil ${actionLabel} (${nextDataset.clips.length} klip).`, 'sukses', 4200);
    } catch (err) {
      if (unmountedRef.current) return;
      const msg =
        err instanceof Error
          ? err.message
          : 'Berkas dataset tidak valid atau rusak. Dataset lama tetap aman.';
      showToast(msg, 'error', 5500);
    }
  };

  const handleClearAiData = async () => {
    if (!dbReady || capturingTarget || isTraining) return;
    const confirmed = window.confirm(
      'Hapus seluruh dataset latih dan model AI offline? Kalibrasi dan Kamus Tahap 1 tidak akan terpengaruh.'
    );
    if (!confirmed) return;
    try {
      await persistQueueRef.current.catch(() => {});
      await clearAiModel();
      await clearAiStorage();
      if (unmountedRef.current) return;
      const empty = createEmptyDataset();
      datasetRef.current = empty;
      setDataset(empty);
      setCandidateModel(null);
      setTrainJob(null);
      setOfflineOnnxFile(null);
      setOfflineMetaFile(null);
      setSessionSeq(1);
      showToast('Dataset latih dan model AI offline berhasil dihapus.', 'info', 4000);
    } catch (err) {
      if (unmountedRef.current) return;
      const msg = err instanceof Error ? err.message : 'Gagal menghapus data AI.';
      showToast(msg, 'error', 5000);
    }
  };

  // Start local 1-click training job via bridge
  const handleStartBridgeTraining = async () => {
    if (!dbReady || isTraining || capturingTarget || bridgeStatus !== 'online') return;
    if (classesWithDataCount < 2) {
      showToast('Rekam minimal 2 kata dengan data latih terlebih dahulu.', 'error');
      return;
    }

    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    trainAbortRef.current?.abort();
    const controller = new AbortController();
    trainAbortRef.current = controller;

    setIsTraining(true);
    setTrainJob({
      jobId: '',
      status: 'queued',
      stage: 'Mengirim dataset',
      progressPct: 4,
      message: 'Mengirim rekaman gerak ke layanan trainer lokal...',
    });

    try {
      const res = await fetch(`${TRAINER_BASE_URL}/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(datasetRef.current),
        signal: controller.signal,
      });
      if (unmountedRef.current || controller.signal.aborted) return;
      if (!res.ok) {
        const detail = await extractBridgeError(
          res,
          `Layanan trainer menolak permintaan (${res.status}).`
        );
        throw new Error(detail);
      }

      const created = (await res.json()) as Partial<TrainerJobStatus> & { job_id?: string };
      if (unmountedRef.current || controller.signal.aborted) return;
      const jobId = created.jobId || created.job_id;
      if (!jobId) {
        throw new Error('Respons trainer lokal tidak menyertakan ID pekerjaan.');
      }

      const pollJob = async () => {
        if (unmountedRef.current || controller.signal.aborted) return;
        try {
          const pollRes = await fetch(`${TRAINER_BASE_URL}/jobs/${encodeURIComponent(jobId)}`, {
            signal: controller.signal,
          });
          if (unmountedRef.current || controller.signal.aborted) return;
          if (!pollRes.ok) {
            const detail = await extractBridgeError(
              pollRes,
              `Gagal memeriksa status pelatihan (${pollRes.status}).`
            );
            throw new Error(detail);
          }
          const statusObj = (await pollRes.json()) as TrainerJobStatus;
          if (unmountedRef.current || controller.signal.aborted) return;
          setTrainJob(statusObj);

          if (statusObj.status === 'error') {
            setIsTraining(false);
            showToast(statusObj.error || statusObj.message || 'Pelatihan model gagal.', 'error', 6000);
            return;
          }

          if (statusObj.status === 'done') {
            const [onnxRes, metaRes] = await Promise.all([
              fetch(`${TRAINER_BASE_URL}/jobs/${encodeURIComponent(jobId)}/model.onnx`, {
                signal: controller.signal,
              }),
              fetch(`${TRAINER_BASE_URL}/jobs/${encodeURIComponent(jobId)}/meta.json`, {
                signal: controller.signal,
              }),
            ]);
            if (unmountedRef.current || controller.signal.aborted) return;
            if (!onnxRes.ok || !metaRes.ok) {
              throw new Error('Model selesai dilatih, tetapi gagal mengunduh berkas artefak.');
            }
            const [onnxBytes, rawMeta] = await Promise.all([
              onnxRes.arrayBuffer(),
              metaRes.json(),
            ]);
            if (unmountedRef.current || controller.signal.aborted) return;
            if (onnxBytes.byteLength === 0) {
              throw new Error('Berkas model ONNX yang diterima kosong.');
            }
            const validMeta = validateModelMeta(rawMeta);
            setCandidateModel({ onnxBytes, meta: validMeta, source: 'bridge' });
            setIsTraining(false);
            showToast(
              'Pelatihan model selesai. Tinjau laporan akurasi lalu klik Aktifkan Model AI.',
              'sukses',
              5000
            );
            return;
          }

          pollTimerRef.current = window.setTimeout(pollJob, 600);
        } catch (err) {
          if (unmountedRef.current || controller.signal.aborted || isAbortError(err)) return;
          setIsTraining(false);
          const msg = err instanceof Error ? err.message : 'Koneksi ke trainer lokal terputus.';
          showToast(msg, 'error', 6000);
        }
      };

      pollTimerRef.current = window.setTimeout(pollJob, 600);
    } catch (err) {
      if (unmountedRef.current || controller.signal.aborted || isAbortError(err)) return;
      setIsTraining(false);
      setTrainJob(null);
      const msg = err instanceof Error ? err.message : 'Gagal memulai pelatihan lokal.';
      showToast(msg, 'error', 6000);
    }
  };

  // Validate and stage offline ONNX + meta pair
  const stageOfflinePair = useCallback(
    async (onnxFile: File, metaFile: File) => {
      setIsLoadingOffline(true);
      try {
        const [onnxBytes, metaText] = await Promise.all([onnxFile.arrayBuffer(), metaFile.text()]);
        if (unmountedRef.current) return;
        if (onnxBytes.byteLength === 0) {
          throw new Error('Berkas signa-model.onnx kosong atau tidak valid.');
        }
        let parsedMeta: unknown;
        try {
          parsedMeta = JSON.parse(metaText);
        } catch {
          throw new Error('Berkas signa-model-meta.json bukan JSON yang valid.');
        }
        const validMeta = validateModelMeta(parsedMeta);
        if (unmountedRef.current) return;
        setCandidateModel({ onnxBytes, meta: validMeta, source: 'offline' });
        showToast(
          'Pasangan model offline berhasil dimuat. Tinjau laporan akurasi di bawah lalu aktifkan.',
          'sukses',
          4800
        );
      } catch (err) {
        if (unmountedRef.current) return;
        const msg =
          err instanceof Error ? err.message : 'Pasangan berkas model tidak valid.';
        showToast(msg, 'error', 5500);
      } finally {
        if (!unmountedRef.current) {
          setIsLoadingOffline(false);
        }
      }
    },
    [showToast]
  );

  const handleSelectOfflineOnnx = (file: File | null) => {
    setOfflineOnnxFile(file);
    if (file && offlineMetaFile) {
      stageOfflinePair(file, offlineMetaFile);
    }
  };

  const handleSelectOfflineMeta = (file: File | null) => {
    setOfflineMetaFile(file);
    if (file && offlineOnnxFile) {
      stageOfflinePair(offlineOnnxFile, file);
    }
  };

  const handleActivateCandidate = async () => {
    if (!candidateModel || isActivating) return;
    setIsActivating(true);
    try {
      await activateAiModel(candidateModel.onnxBytes, candidateModel.meta);
      if (unmountedRef.current) return;
      setCandidateModel(null);
      setOfflineOnnxFile(null);
      setOfflineMetaFile(null);
      showToast('Model AI aktif dan tersimpan di peramban. Terjemahan langsung kini memakai AI offline.', 'sukses', 5000);
    } catch (err) {
      if (unmountedRef.current) return;
      const msg =
        err instanceof Error ? err.message : 'Gagal mengaktifkan model AI.';
      showToast(msg, 'error', 6000);
    } finally {
      if (!unmountedRef.current) {
        setIsActivating(false);
      }
    }
  };

  const handleDeactivateModel = async () => {
    if (isActivating) return;
    setIsActivating(true);
    try {
      await clearAiModel();
      if (unmountedRef.current) return;
      showToast('Model AI dinonaktifkan. Pengenalan kembali ke algoritma Tahap 1.', 'info', 4000);
    } catch (err) {
      if (unmountedRef.current) return;
      const msg = err instanceof Error ? err.message : 'Gagal menonaktifkan model AI.';
      showToast(msg, 'error', 5000);
    } finally {
      if (!unmountedRef.current) {
        setIsActivating(false);
      }
    }
  };

  const displayedMeta = candidateModel?.meta ?? aiModelMeta;
  const viewingCandidate = Boolean(candidateModel);
  const displayedWordCount = displayedMeta
    ? displayedMeta.labels.filter((l) => l.id !== TRANSITION_LABEL_ID).length
    : 0;
  const evalReport = displayedMeta?.evalReport ?? null;
  const transitionPct = Math.min(100, Math.round((transitionWindows / TARGET_TRANSITION_WINDOWS) * 100));
  const safeTrainPct =
    trainJob && Number.isFinite(trainJob.progressPct)
      ? Math.min(100, Math.max(0, trainJob.progressPct))
      : 0;
  const mutatingDisabled = !dbReady || Boolean(capturingTarget) || isTraining;

  return (
    <div className="page-training">
      <div className="page-head-row">
        <div>
          <h1 className="page-h1">Latih AI</h1>
          <p className="page-sub">
            Kumpulkan rekaman gerak multi-sesi, latih model pengenalan kata offline, dan evaluasi
            akurasinya sebelum dipakai langsung.
          </p>
        </div>
        <span className="quiet-count">
          <span className="mono">{wordLabels.length}</span> kata,{' '}
          <span className="mono">{dataset.clips.length}</span> rekaman
        </span>
      </div>

      {/* SECTION 1: PROFIL PEMAKAI & SESI (PORCELAIN ISLAND #1) */}
      <section className="porcelain-island tr-island" aria-label="Profil pemakai dan sesi rekaman">
        <div className="tr-island-head">
          <div>
            <h2 className="island-title">Profil pemakai dan sesi</h2>
            <p className="island-desc">
              Pisahkan sesi setiap kali melepas lalu memakai ulang perangkat Signa agar evaluasi
              lintas-sesi jujur dan akurat.
            </p>
          </div>
          <div className="tr-readiness-group" aria-label="Status kesiapan kalibrasi">
            <span className={`tr-ready-chip ${calibrationDone ? 'is-ok' : 'is-warn'}`}>
              <i className={`tr-dot ${calibrationDone ? 'is-ok' : 'is-warn'}`} />
              Pelacakan lima jari: {calibrationDone ? 'Siap' : 'Belum'}
            </span>
            <span className={`tr-ready-chip ${orientCalReady ? 'is-ok' : 'is-warn'}`}>
              <i className={`tr-dot ${orientCalReady ? 'is-ok' : 'is-warn'}`} />
              Orientasi 3D tiga sumbu: {orientCalReady ? 'Siap' : 'Belum'}
            </span>
            {(!calibrationDone || !orientCalReady) && (
              <button
                type="button"
                className="text-action is-primary"
                onClick={() => setActiveTab('kalibrasi')}
              >
                Lengkapi di Kalibrasi
              </button>
            )}
            {!source && (
              <button
                type="button"
                className="text-action"
                onClick={() => setActiveTab('live')}
              >
                Hubungkan perangkat di Live
              </button>
            )}
          </div>
        </div>

        <div className="tr-profile-grid">
          <div className="tr-field">
            <label htmlFor="tr-user-id">Nama pemakai</label>
            <input
              id="tr-user-id"
              type="text"
              maxLength={40}
              value={userId}
              onChange={(e) => {
                const val = e.target.value;
                setUserId(val);
                setSessionSeq(highestSessionSeqForUser(val, datasetRef.current.clips));
              }}
              placeholder="Mis. Andi atau pengguna-1"
            />
            {knownUsers.length > 0 && (
              <div className="tr-user-pills" role="group" aria-label="Pemakai sebelumnya">
                {knownUsers.map((u) => (
                  <button
                    key={u}
                    type="button"
                    className={`soft-pill${u === userId.trim() ? ' is-active' : ''}`}
                    onClick={() => handleSelectUserPill(u)}
                  >
                    {u}
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="tr-session-box">
            <span className="tr-session-label">Sesi aktif saat ini</span>
            <div className="tr-session-row">
              <strong className="tr-session-id">{activeSessionId}</strong>
              <button
                type="button"
                className="soft-pill"
                onClick={handleNewSession}
                disabled={Boolean(capturingTarget)}
              >
                Mulai sesi baru
              </button>
            </div>
            <p className="field-hint">
              Rekam minimal dua sesi berbeda per pemakai agar model tahan terhadap sedikit pergeseran
              posisi sarung tangan.
            </p>
          </div>
        </div>
      </section>

      {/* SECTION 2: KOLEKSI DATA KATA & TRANSISI */}
      <section className="tr-collection-section" aria-label="Koleksi data kata dan transisi">
        <div className="tr-section-head">
          <div>
            <h2 className="tr-section-title">Koleksi data kata dan transisi</h2>
            <p className="tr-section-sub">
              {dbReady
                ? 'Setiap rekaman langsung diperiksa kestabilan laju data dan orientasi 3D sebelum disimpan.'
                : 'Memuat dataset lokal...'}
            </p>
          </div>
        </div>

        {/* Mandatory __TRANSISI__ highlight block */}
        <article className="tr-transition-block" aria-label="Data negatif transisi dan diam">
          <div className="tr-trans-top">
            <div>
              <div className="tr-title-inline">
                <h3>Transisi / Diam</h3>
                <span className="tr-badge is-sapphire">Wajib</span>
              </div>
              <p className="tr-trans-lead">
                Mengajarkan model kapan harus diam dan mengabaikan gerakan jeda di antara dua kata.
              </p>
            </div>
            <div className="tr-trans-cta">
              <div className="tr-trans-stats">
                <strong className="mono">
                  {transitionWindows} / {TARGET_TRANSITION_WINDOWS} jendela
                </strong>
                <span>
                  <span className="mono">{transitionClips.length}</span> rekaman (target minimal 3
                  rekaman)
                </span>
              </div>
              <button
                type="button"
                className="pill-btn is-dark"
                onClick={handleRecordTransition}
                disabled={mutatingDisabled}
              >
                {capturingTarget === TRANSITION_LABEL_ID ? 'Merekam...' : 'Rekam 10 detik'}
              </button>
            </div>
          </div>

          <div
            className="tr-bar-track"
            role="progressbar"
            aria-label="Progres rekaman transisi"
            aria-valuemin={0}
            aria-valuemax={TARGET_TRANSITION_WINDOWS}
            aria-valuenow={Math.min(transitionWindows, TARGET_TRANSITION_WINDOWS)}
          >
            <div
              className={`tr-bar-fill${transitionWindows >= TARGET_TRANSITION_WINDOWS ? ' is-ok' : ''}`}
              style={{ width: `${transitionPct}%` }}
            />
          </div>

          <ol className="tr-guidance-grid">
            <li>
              <strong>Tangan diam atau santai</strong>
              <span>Biarkan jari rileks di berbagai sudut dan kemiringan alami.</span>
            </li>
            <li>
              <strong>Pindah cepat antar-pose acak</strong>
              <span>Ubah bentuk tangan terus-menerus tanpa menahan satu isyarat.</span>
            </li>
            <li>
              <strong>Gerakan harian non-isyarat</strong>
              <span>Gerakkan tangan seperti mengangkat, menurunkan, atau memegang benda.</span>
            </li>
          </ol>
        </article>

        {/* Word list directly on #FFFFFF */}
        {wordLabels.length === 0 ? (
          <div className="tr-empty-words">
            <p className="empty-lead">Belum ada kata di daftar latih AI.</p>
            <p className="empty-sub">
              Tambahkan kata baru di panel bawah, atau salin langsung dari Kamus gestur Tahap 1 untuk
              mulai merekam rekaman gerak.
            </p>
            {data.kamus.length > 0 && (
              <button
                type="button"
                className="pill-btn is-soft"
                onClick={handleCopyFromKamus}
                disabled={mutatingDisabled}
              >
                Salin kata dari Kamus ({data.kamus.length})
              </button>
            )}
          </div>
        ) : (
          <div className="tr-word-list">
            {wordLabels.map((label) => {
              const st = wordStatsMap.get(label.id) ?? { clips: 0, sessions: 0, users: 0 };
              const tier =
                st.clips >= TARGET_CLIPS_PER_WORD
                  ? 'is-ok'
                  : st.clips >= READY_CLIPS_PER_WORD
                    ? 'is-ready'
                    : 'is-low';
              const pct = Math.min(100, Math.round((st.clips / TARGET_CLIPS_PER_WORD) * 100));
              const busyThis = capturingTarget === label.id;
              const disabled = mutatingDisabled;

              return (
                <article key={label.id} className="tr-word-row">
                  <div className="tr-word-info">
                    <div className="tr-title-inline">
                      <h3>{label.nama}</h3>
                      <span className="tr-badge">
                        {label.kind === 'dinamis' ? 'Gerak dinamis' : 'Pose statis'}
                      </span>
                    </div>
                    <p className="g-phrase">“{label.ucapan || label.nama}”</p>
                    <div className="tr-word-progress">
                      <div className="tr-bar-track is-slim">
                        <div className={`tr-bar-fill ${tier}`} style={{ width: `${pct}%` }} />
                      </div>
                      <div className="tr-word-meta">
                        <span className={`mono tr-clip-count ${tier}`}>
                          {st.clips} / {TARGET_CLIPS_PER_WORD} klip
                        </span>
                        <span>
                          <span className="mono">{st.sessions}</span> sesi
                        </span>
                        <span>
                          <span className="mono">{st.users}</span> pengguna
                        </span>
                      </div>
                    </div>
                  </div>

                  <div className="tr-word-actions">
                    {label.kind === 'statis' ? (
                      <button
                        type="button"
                        className="pill-btn is-soft"
                        disabled={disabled}
                        onClick={() => handleCaptureWord(label, 5)}
                      >
                        {busyThis ? 'Merekam...' : 'Rekam 5× cepat'}
                      </button>
                    ) : (
                      <>
                        <button
                          type="button"
                          className="pill-btn is-soft"
                          disabled={disabled}
                          onClick={() => handleCaptureWord(label, 1)}
                        >
                          {busyThis ? 'Merekam...' : 'Rekam gerak'}
                        </button>
                        <button
                          type="button"
                          className="soft-pill"
                          disabled={disabled}
                          onClick={() => handleCaptureWord(label, 3)}
                        >
                          Rekam 3× gerak
                        </button>
                      </>
                    )}
                    <button
                      type="button"
                      className="text-action is-danger"
                      disabled={disabled}
                      onClick={() => handleDeleteWord(label)}
                    >
                      Hapus
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        )}

        {/* Add Word & Dataset Backup Porcelain Island */}
        <div className="porcelain-island tr-island tr-add-island">
          <form className="tr-add-form" onSubmit={handleAddWord} autoComplete="off">
            <div className="tr-island-head">
              <div>
                <h3 className="island-title">Tambah kata ke dataset</h3>
                <p className="island-desc">
                  Target optimal 20 klip per kata dari minimal dua sesi berbeda agar model stabil.
                </p>
              </div>
              <button
                type="button"
                className="soft-pill"
                onClick={handleCopyFromKamus}
                disabled={mutatingDisabled}
              >
                Salin kata dari Kamus
              </button>
            </div>

            <div className="tr-add-inputs">
              <input
                type="text"
                maxLength={40}
                value={newNama}
                onChange={(e) => setNewNama(e.target.value)}
                placeholder="Nama kata (mis. Halo atau Terima kasih)"
                aria-label="Nama kata"
                required
              />
              <input
                type="text"
                maxLength={120}
                value={newUcapan}
                onChange={(e) => setNewUcapan(e.target.value)}
                placeholder="Ucapan suara (opsional)"
                aria-label="Ucapan suara opsional"
              />
              <div className="seg-group tr-kind-seg" role="group" aria-label="Jenis gerakan kata">
                <button
                  type="button"
                  className={`seg-btn${newKind === 'statis' ? ' is-active' : ''}`}
                  aria-pressed={newKind === 'statis'}
                  onClick={() => setNewKind('statis')}
                >
                  Pose statis
                </button>
                <button
                  type="button"
                  className={`seg-btn${newKind === 'dinamis' ? ' is-active' : ''}`}
                  aria-pressed={newKind === 'dinamis'}
                  onClick={() => setNewKind('dinamis')}
                >
                  Gerak dinamis
                </button>
              </div>
              <button
                type="submit"
                className="pill-btn is-dark"
                disabled={mutatingDisabled}
              >
                Tambah kata
              </button>
            </div>
          </form>

          <div className="tr-backup-row">
            <div className="tr-backup-actions">
              <button
                type="button"
                className="soft-pill"
                onClick={handleExportDataset}
                disabled={!dbReady || isTraining}
              >
                Ekspor dataset JSON
              </button>
              <button
                type="button"
                className="soft-pill"
                onClick={() => importDatasetInputRef.current?.click()}
                disabled={mutatingDisabled}
              >
                Impor dataset JSON
              </button>
              <input
                ref={importDatasetInputRef}
                type="file"
                accept=".json,application/json"
                hidden
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleImportDatasetFile(file);
                  e.target.value = '';
                }}
              />
            </div>

            <button
              type="button"
              className="pill-btn is-danger"
              onClick={handleClearAiData}
              disabled={mutatingDisabled}
            >
              Hapus dataset &amp; model AI
            </button>
          </div>
        </div>
      </section>

      {/* SECTION 3: PELATIHAN MODEL AI (PORCELAIN ISLAND — BRIDGE LOKAL + CLI OFFLINE) */}
      <section className="porcelain-island tr-island" aria-label="Pelatihan model AI">
        <div className="tr-island-head">
          <div>
            <h2 className="island-title">Pelatihan model AI</h2>
            <p className="island-desc">
              Latih langsung satu klik lewat layanan trainer lokal, atau jalankan skrip CLI offline
              lalu unggah berkas model hasilnya.
            </p>
          </div>
          <div className="tr-bridge-head-actions">
            <span
              className={`tr-ready-chip ${
                bridgeStatus === 'online'
                  ? 'is-ok'
                  : bridgeStatus === 'checking'
                    ? 'is-muted'
                    : 'is-warn'
              }`}
            >
              <i
                className={`tr-dot ${
                  bridgeStatus === 'online'
                    ? 'is-ok'
                    : bridgeStatus === 'checking'
                      ? 'is-muted'
                      : 'is-warn'
                }`}
              />
              {bridgeStatus === 'online'
                ? 'Trainer lokal siap'
                : bridgeStatus === 'checking'
                  ? 'Memeriksa trainer lokal...'
                  : 'Trainer lokal tidak aktif'}
            </span>
            <button
              type="button"
              className="soft-pill"
              onClick={() => checkBridgeHealth(true)}
              disabled={isTraining}
            >
              Cek trainer lokal
            </button>
          </div>
        </div>

        {/* 1-Click Local Bridge Area */}
        {bridgeStatus === 'online' && (
          <div className="tr-bridge-panel">
            <div className="tr-bridge-row">
              <div>
                <p className="tr-bridge-summary">
                  Siap melatih <span className="mono">{classesWithDataCount}</span> kelas kata dan{' '}
                  <span className="mono">{transitionClips.length}</span> rekaman transisi di komputer
                  lokal ini.
                </p>
                {classesWithDataCount < 2 && (
                  <p className="field-hint">
                    Minimal 2 kata dengan rekaman gerak diperlukan sebelum memulai pelatihan.
                  </p>
                )}
              </div>
              <button
                type="button"
                className="pill-btn is-dark"
                onClick={handleStartBridgeTraining}
                disabled={mutatingDisabled || classesWithDataCount < 2}
              >
                {isTraining ? 'Sedang melatih...' : 'Latih Model AI'}
              </button>
            </div>

            {trainJob && (
              <div className="tr-job-progress" aria-live="polite">
                <div className="tr-job-head">
                  <span>{trainJob.stage || 'Memproses pelatihan'}</span>
                  <span className="mono">{Math.round(safeTrainPct)}%</span>
                </div>
                <div className="tr-bar-track">
                  <div
                    className={`tr-bar-fill${trainJob.status === 'done' ? ' is-ok' : ''}`}
                    style={{ width: `${safeTrainPct}%` }}
                  />
                </div>
                {trainJob.message && <p className="field-hint">{trainJob.message}</p>}
              </div>
            )}
          </div>
        )}

        {/* Offline CLI & Manual Pair Import (Always available fallback) */}
        <div className="tr-offline-panel">
          <div className="tr-offline-guide">
            <h3 className="tr-sub-heading">Mode CLI offline</h3>
            <p className="island-desc">
              Ekspor dataset JSON di atas, jalankan perintah pelatihan di terminal, lalu pilih kedua
              berkas hasil pelatihan bersama-sama.
            </p>
            <div className="tr-cli-box">
              <code>cd GloveCode/trainer</code>
              <code>uv run signa-train --dataset ..\dataset.json --out .\artifacts\latest</code>
            </div>
          </div>

          <div className="tr-offline-pickers">
            <div className="tr-picker-item">
              <button
                type="button"
                className="soft-pill"
                onClick={() => onnxInputRef.current?.click()}
                disabled={isLoadingOffline || isTraining}
              >
                Pilih signa-model.onnx
              </button>
              <span className="tr-file-name">
                {offlineOnnxFile ? offlineOnnxFile.name : 'Belum dipilih'}
              </span>
              <input
                ref={onnxInputRef}
                type="file"
                accept=".onnx,application/octet-stream"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0] ?? null;
                  handleSelectOfflineOnnx(f);
                  e.target.value = '';
                }}
              />
            </div>

            <div className="tr-picker-item">
              <button
                type="button"
                className="soft-pill"
                onClick={() => metaInputRef.current?.click()}
                disabled={isLoadingOffline || isTraining}
              >
                Pilih signa-model-meta.json
              </button>
              <span className="tr-file-name">
                {offlineMetaFile ? offlineMetaFile.name : 'Belum dipilih'}
              </span>
              <input
                ref={metaInputRef}
                type="file"
                accept=".json,application/json"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0] ?? null;
                  handleSelectOfflineMeta(f);
                  e.target.value = '';
                }}
              />
            </div>

            {offlineOnnxFile && offlineMetaFile && (
              <button
                type="button"
                className="pill-btn is-soft"
                disabled={isLoadingOffline}
                onClick={() => stageOfflinePair(offlineOnnxFile, offlineMetaFile)}
              >
                {isLoadingOffline ? 'Memvalidasi...' : 'Muat ulang pasangan model'}
              </button>
            )}
          </div>
        </div>
      </section>

      {/* SECTION 4: LAPORAN AKURASI & AKTIVASI MODEL */}
      <section className="tr-eval-section" aria-label="Laporan akurasi dan aktivasi model AI">
        <div className="tr-section-head">
          <div>
            <h2 className="tr-section-title">Laporan akurasi dan aktivasi model</h2>
            <p className="tr-section-sub">
              {viewingCandidate
                ? 'Meninjau model kandidat baru sebelum diaktifkan ke penerjemah langsung.'
                : aiModelMeta
                  ? 'Model AI aktif saat ini tersimpan lokal di peramban dan bekerja penuh tanpa internet.'
                  : 'Belum ada model AI yang dimuat. Latih atau impor pasangan model untuk melihat laporan akurasi.'}
            </p>
          </div>
        </div>

        {displayedMeta && evalReport ? (
          <div className="porcelain-island tr-island tr-eval-island">
            <div className="tr-eval-top">
              <div>
                <div className="tr-title-inline">
                  <span
                    className={`tr-verdict-pill ${
                      evalReport.verdict === 'SIAP_PAKAI' ? 'is-ok' : 'is-warn'
                    }`}
                  >
                    {evalReport.verdict === 'SIAP_PAKAI' ? 'SIAP PAKAI' : 'PERLU DATA TAMBAHAN'}
                  </span>
                  <span className="tr-badge">
                    {viewingCandidate ? 'Kandidat baru' : 'Aktif saat ini'}
                  </span>
                </div>
                <p className="island-desc">
                  Dilatih pada {formatTrainedAt(displayedMeta.trainedAt)} dengan{' '}
                  {displayedMeta.usesOrientation
                    ? 'pelacakan lima jari dan orientasi 3D.'
                    : 'pelacakan lima jari.'}
                </p>
              </div>

              <div className="tr-eval-actions">
                {viewingCandidate && (
                  <>
                    <button
                      type="button"
                      className="pill-btn is-dark"
                      onClick={handleActivateCandidate}
                      disabled={isActivating}
                    >
                      {isActivating ? 'Mengaktifkan...' : 'Aktifkan Model AI'}
                    </button>
                    <button
                      type="button"
                      className="text-action"
                      onClick={() => setCandidateModel(null)}
                      disabled={isActivating}
                    >
                      Batal tinjau
                    </button>
                  </>
                )}
                {aiModelMeta && (
                  <button
                    type="button"
                    className="pill-btn is-danger"
                    onClick={handleDeactivateModel}
                    disabled={isActivating}
                  >
                    Nonaktifkan Model AI
                  </button>
                )}
              </div>
            </div>

            {(evalReport.verdict === 'PERLU_DATA' || evalReport.warnings.length > 0) && (
              <div className="soft-alert tr-advisory" role="status">
                <strong>Saran perbaikan sebelum dipakai di presentasi</strong>
                {evalReport.warnings.length > 0 ? (
                  <ul className="tr-warning-list">
                    {evalReport.warnings.map((w, idx) => (
                      <li key={idx}>{w}</li>
                    ))}
                  </ul>
                ) : (
                  <p>
                    Model masih memerlukan tambahan rekaman pada kata yang lemah atau sesi yang lebih
                    beragam. Kamu tetap dapat mengaktifkannya untuk uji coba.
                  </p>
                )}
              </div>
            )}

            {/* Key numeric metrics strip */}
            <div className="tr-metrics-grid">
              <div className="tr-metric-tile">
                <span>Macro F1</span>
                <strong className="mono">{(evalReport.macroF1 * 100).toFixed(1)}%</strong>
              </div>
              <div className="tr-metric-tile">
                <span>Akurasi</span>
                <strong className="mono">{(evalReport.accuracy * 100).toFixed(1)}%</strong>
              </div>
              <div className="tr-metric-tile">
                <span>Salah baca transisi</span>
                <strong className="mono">
                  {evalReport.streamingTransitionFprPerMin.toFixed(1)} FP/menit
                </strong>
              </div>
              <div className="tr-metric-tile">
                <span>Validasi</span>
                <strong>{formatSplitMode(evalReport.splitMode)}</strong>
              </div>
              <div className="tr-metric-tile">
                <span>Jumlah kata</span>
                <strong className="mono">{displayedWordCount} kata</strong>
              </div>
              {!viewingCandidate && (activeEngineStatus === 'ai' || aiInferenceMs > 0) && (
                <div className="tr-metric-tile">
                  <span>Kecepatan inferensi</span>
                  <strong className="mono">
                    {aiInferenceMs > 0 ? `${aiInferenceMs.toFixed(1)} ms` : 'Siap'}
                  </strong>
                </div>
              )}
            </div>

            {/* Per-word F1 progress rows */}
            {evalReport.perClass.length > 0 && (
              <div className="tr-perclass-block">
                <h3 className="tr-sub-heading">Skor F1 per kata</h3>
                <div className="tr-perclass-list">
                  {evalReport.perClass.map((cls) => {
                    const pct = Math.round(cls.f1 * 100);
                    const isWeak = cls.f1 < 0.8;
                    return (
                      <div key={cls.labelId} className={`tr-class-row${isWeak ? ' is-weak' : ''}`}>
                        <div className="tr-class-name">
                          <span>{cls.nama}</span>
                          {isWeak && <span className="tr-weak-tag">Perlu sampel</span>}
                        </div>
                        <div className="tr-bar-track is-slim">
                          <div
                            className={`tr-bar-fill ${isWeak ? 'is-low' : 'is-ok'}`}
                            style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
                          />
                        </div>
                        <span className="mono tr-class-f1">{pct}%</span>
                        <span className="tr-class-support">
                          <span className="mono">{cls.support}</span> jendela
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Top confused word pairs */}
            {evalReport.topConfusions.length > 0 && (
              <div className="tr-confusion-block">
                <h3 className="tr-sub-heading">Pasangan kata yang sering tertukar</h3>
                <ul className="tr-confusion-list">
                  {evalReport.topConfusions.map((pair, idx) => (
                    <li key={`${pair.actualId}-${pair.predictedId}-${idx}`}>
                      “{pair.actualNama}” sering terbaca “{pair.predictedNama}” (
                      <span className="mono">{pair.count}×</span>) — tambahkan sampel atau perjelas
                      lekuk jari.
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        ) : (
          <div className="tr-eval-empty">
            <p className="empty-lead">Belum ada laporan model AI.</p>
            <p className="empty-sub">
              Kumpulkan minimal dua kata beserta rekaman transisi, lalu jalankan pelatihan lokal atau
              impor pasangan berkas model dari CLI offline.
            </p>
          </div>
        )}
      </section>
    </div>
  );
};
