import {
  ClipQuality,
  CompactFrame,
  EvalReport,
  FEATURE_SCHEMA_VERSION,
  GestureKind,
  QualityVerdict,
  SignaDatasetV1,
  SignaModelMeta,
  SplitMode,
  TRANSITION_LABEL_ID,
  TrainingClip,
  TrainingLabel,
} from '../types/ai';

const TRAINING_DB_NAME = 'signaTrainingDB';
const TRAINING_STORE = 'datasets';
const TRAINING_KEY = 'active';

const MODEL_DB_NAME = 'signaModelDB';
const MODEL_STORE = 'models';
const MODEL_KEY = 'active';

const DB_VERSION = 1;

const VALID_KINDS = new Set<GestureKind>(['statis', 'dinamis', 'transisi']);
const VALID_SPLIT_MODES = new Set<SplitMode>(['cross-user', 'cross-session', 'single-session']);
const VALID_VERDICTS = new Set<QualityVerdict>(['SIAP_PAKAI', 'PERLU_DATA']);

interface StoredModelRecord {
  onnxBytes: ArrayBuffer;
  meta: SignaModelMeta;
}

function defaultTransitionLabel(): TrainingLabel {
  return {
    id: TRANSITION_LABEL_ID,
    nama: 'Transisi / Diam',
    ucapan: '',
    kind: 'transisi',
  };
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

function isTupleOfFinite(v: unknown, len: number): v is number[] {
  return Array.isArray(v) && v.length === len && v.every((x) => isFiniteNumber(x));
}

function validateLabel(raw: unknown, idx: number): TrainingLabel {
  if (!isPlainObject(raw)) {
    throw new Error(`Label pada indeks ${idx} tidak valid.`);
  }
  const { id, nama, ucapan, kind } = raw;
  if (typeof id !== 'string' || id.trim().length === 0) {
    throw new Error(`ID label pada indeks ${idx} wajib berupa teks tidak kosong.`);
  }
  if (typeof nama !== 'string') {
    throw new Error(`Nama label "${id}" tidak valid.`);
  }
  if (typeof ucapan !== 'string') {
    throw new Error(`Teks ucapan label "${id}" tidak valid.`);
  }
  if (typeof kind !== 'string' || !VALID_KINDS.has(kind as GestureKind)) {
    throw new Error(`Jenis isyarat label "${id}" tidak valid: "${String(kind)}".`);
  }
  return {
    id,
    nama,
    ucapan,
    kind: kind as GestureKind,
  };
}

function validateCompactFrame(raw: unknown, clipId: string, idx: number): CompactFrame {
  if (!isPlainObject(raw)) {
    throw new Error(`Frame #${idx} pada klip "${clipId}" tidak valid.`);
  }
  if (!isFiniteNumber(raw.tMs)) {
    throw new Error(`Stempel waktu frame #${idx} pada klip "${clipId}" tidak valid.`);
  }
  if (!isTupleOfFinite(raw.jari, 5)) {
    throw new Error(`Data jari frame #${idx} pada klip "${clipId}" harus berisi 5 angka.`);
  }
  const q = raw.q === null || raw.q === undefined ? null : raw.q;
  if (q !== null && !isTupleOfFinite(q, 4)) {
    throw new Error(`Data orientasi frame #${idx} pada klip "${clipId}" tidak valid.`);
  }
  const a = raw.a === null || raw.a === undefined ? null : raw.a;
  if (a !== null && !isTupleOfFinite(a, 3)) {
    throw new Error(`Data akselerasi frame #${idx} pada klip "${clipId}" tidak valid.`);
  }
  if (!isFiniteNumber(raw.g)) {
    throw new Error(`Data kecepatan gerak frame #${idx} pada klip "${clipId}" tidak valid.`);
  }
  return {
    tMs: raw.tMs,
    jari: [raw.jari[0], raw.jari[1], raw.jari[2], raw.jari[3], raw.jari[4]],
    q: q ? [q[0], q[1], q[2], q[3]] : null,
    a: a ? [a[0], a[1], a[2]] : null,
    g: raw.g,
  };
}

function validateClipQuality(raw: unknown, clipId: string): ClipQuality {
  if (!isPlainObject(raw)) {
    throw new Error(`Data kualitas pada klip "${clipId}" tidak valid.`);
  }
  if (
    !isFiniteNumber(raw.hz) ||
    !isFiniteNumber(raw.maxGapMs) ||
    typeof raw.hasOrientation !== 'boolean' ||
    typeof raw.ok !== 'boolean' ||
    !Array.isArray(raw.issues) ||
    !raw.issues.every((x) => typeof x === 'string')
  ) {
    throw new Error(`Ringkasan kualitas pada klip "${clipId}" tidak lengkap atau rusak.`);
  }
  return {
    hz: raw.hz,
    maxGapMs: raw.maxGapMs,
    hasOrientation: raw.hasOrientation,
    ok: raw.ok,
    issues: [...raw.issues],
  };
}

function validateClip(raw: unknown, idx: number): TrainingClip {
  if (!isPlainObject(raw)) {
    throw new Error(`Klip pada indeks ${idx} tidak valid.`);
  }
  const clipId = typeof raw.clipId === 'string' && raw.clipId.length > 0 ? raw.clipId : `#${idx}`;
  if (typeof raw.clipId !== 'string' || raw.clipId.trim().length === 0) {
    throw new Error(`ID klip pada indeks ${idx} tidak valid.`);
  }
  if (typeof raw.labelId !== 'string' || raw.labelId.trim().length === 0) {
    throw new Error(`Label klip "${clipId}" tidak valid.`);
  }
  if (typeof raw.userId !== 'string' || typeof raw.sessionId !== 'string' || typeof raw.recordedAt !== 'string') {
    throw new Error(`Metadata sesi pada klip "${clipId}" tidak valid.`);
  }
  const qM = raw.qM === null || raw.qM === undefined ? null : raw.qM;
  if (qM !== null && !isTupleOfFinite(qM, 4)) {
    throw new Error(`Kalibrasi orientasi (qM) pada klip "${clipId}" tidak valid.`);
  }
  if (!isFiniteNumber(raw.durationMs) || raw.durationMs < 0) {
    throw new Error(`Durasi pada klip "${clipId}" tidak valid.`);
  }
  if (!Array.isArray(raw.frames)) {
    throw new Error(`Daftar frame pada klip "${clipId}" harus berupa larik.`);
  }
  const frames = raw.frames.map((f, fIdx) => validateCompactFrame(f, clipId, fIdx));
  const quality = validateClipQuality(raw.quality, clipId);

  return {
    clipId: raw.clipId,
    labelId: raw.labelId,
    userId: raw.userId,
    sessionId: raw.sessionId,
    recordedAt: raw.recordedAt,
    qM: qM ? [qM[0], qM[1], qM[2], qM[3]] : null,
    durationMs: raw.durationMs,
    frames,
    quality,
  };
}

function ensureTransitionAtZero(labels: TrainingLabel[]): TrainingLabel[] {
  const seen = new Set<string>();
  const deduped: TrainingLabel[] = [];
  for (const label of labels) {
    if (!seen.has(label.id)) {
      seen.add(label.id);
      deduped.push(label);
    }
  }
  const transIdx = deduped.findIndex((l) => l.id === TRANSITION_LABEL_ID);
  if (transIdx === -1) {
    return [defaultTransitionLabel(), ...deduped];
  }
  const transLabel: TrainingLabel = {
    ...deduped[transIdx],
    id: TRANSITION_LABEL_ID,
    kind: 'transisi',
  };
  const rest = deduped.filter((_, i) => i !== transIdx);
  return [transLabel, ...rest];
}

function openDb(dbName: string, storeName: string): Promise<IDBDatabase> {
  if (typeof indexedDB === 'undefined') {
    return Promise.reject(new Error('Penyimpanan lokal IndexedDB tidak tersedia di peramban ini.'));
  }
  return new Promise<IDBDatabase>((resolve, reject) => {
    const req = indexedDB.open(dbName, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(storeName)) {
        db.createObjectStore(storeName);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () =>
      reject(req.error ?? new Error(`Gagal membuka penyimpanan lokal "${dbName}".`));
    req.onblocked = () =>
      reject(new Error(`Penyimpanan lokal "${dbName}" sedang diblokir oleh tab lain.`));
  });
}

async function idbGet<T>(dbName: string, storeName: string, key: string): Promise<T | undefined> {
  const db = await openDb(dbName, storeName);
  try {
    return await new Promise<T | undefined>((resolve, reject) => {
      const tx = db.transaction(storeName, 'readonly');
      const store = tx.objectStore(storeName);
      const req = store.get(key);
      req.onsuccess = () => resolve(req.result as T | undefined);
      req.onerror = () =>
        reject(req.error ?? new Error(`Gagal membaca data dari "${dbName}".`));
      tx.onerror = () =>
        reject(tx.error ?? new Error(`Transaksi pembacaan data dari "${dbName}" gagal.`));
      tx.onabort = () =>
        reject(tx.error ?? new Error(`Transaksi pembacaan data dari "${dbName}" dibatalkan.`));
    });
  } finally {
    db.close();
  }
}

async function idbPut<T>(dbName: string, storeName: string, key: string, value: T): Promise<void> {
  const db = await openDb(dbName, storeName);
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(storeName, 'readwrite');
      const store = tx.objectStore(storeName);
      store.put(value, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () =>
        reject(tx.error ?? new Error(`Gagal menyimpan data ke "${dbName}".`));
      tx.onabort = () =>
        reject(tx.error ?? new Error(`Transaksi penyimpanan ke "${dbName}" dibatalkan.`));
    });
  } finally {
    db.close();
  }
}

async function idbClear(dbName: string, storeName: string): Promise<void> {
  const db = await openDb(dbName, storeName);
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(storeName, 'readwrite');
      const store = tx.objectStore(storeName);
      store.clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () =>
        reject(tx.error ?? new Error(`Gagal menghapus data pada "${dbName}".`));
      tx.onabort = () =>
        reject(tx.error ?? new Error(`Penghapusan data pada "${dbName}" dibatalkan.`));
    });
  } finally {
    db.close();
  }
}

export function createEmptyDataset(): SignaDatasetV1 {
  return {
    version: 1,
    featureSchema: FEATURE_SCHEMA_VERSION,
    labels: [defaultTransitionLabel()],
    clips: [],
  };
}

export function parseImportedDataset(text: string): SignaDatasetV1 {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new Error('Berkas dataset rusak atau bukan JSON yang valid.');
  }

  if (!isPlainObject(raw)) {
    throw new Error('Struktur dataset tidak valid: isi berkas harus berupa objek JSON.');
  }
  if (raw.version !== 1) {
    throw new Error(`Versi dataset tidak didukung (${String(raw.version ?? 'kosong')}). Wajib versi 1.`);
  }
  if (raw.featureSchema !== FEATURE_SCHEMA_VERSION) {
    throw new Error(
      `Skema fitur dataset tidak kompatibel ("${String(raw.featureSchema ?? 'kosong')}"). Wajib "${FEATURE_SCHEMA_VERSION}".`
    );
  }
  if (!Array.isArray(raw.labels)) {
    throw new Error('Daftar label dataset tidak valid (harus berupa larik).');
  }
  if (!Array.isArray(raw.clips)) {
    throw new Error('Daftar klip dataset tidak valid (harus berupa larik).');
  }

  const validatedLabels = raw.labels.map((item, idx) => validateLabel(item, idx));
  const labels = ensureTransitionAtZero(validatedLabels);
  const clips = raw.clips.map((item, idx) => validateClip(item, idx));

  return {
    version: 1,
    featureSchema: FEATURE_SCHEMA_VERSION,
    labels,
    clips,
  };
}

export function validateModelMeta(raw: unknown): SignaModelMeta {
  if (!isPlainObject(raw)) {
    throw new Error('Metadata model tidak valid: harus berupa objek JSON.');
  }
  if (raw.version !== 1) {
    throw new Error(`Versi metadata model tidak didukung (${String(raw.version ?? 'kosong')}). Wajib versi 1.`);
  }
  if (raw.featureSchema !== FEATURE_SCHEMA_VERSION) {
    throw new Error(
      `Skema fitur model tidak kompatibel ("${String(raw.featureSchema ?? 'kosong')}"). Wajib "${FEATURE_SCHEMA_VERSION}".`
    );
  }
  if (typeof raw.trainedAt !== 'string' || raw.trainedAt.trim().length === 0) {
    throw new Error('Metadata model tidak valid: waktu pelatihan (trainedAt) kosong.');
  }
  if (typeof raw.usesOrientation !== 'boolean') {
    throw new Error('Metadata model tidak valid: properti usesOrientation harus boolean.');
  }
  if (!Array.isArray(raw.labels) || raw.labels.length === 0) {
    throw new Error('Metadata model tidak valid: daftar kelas (labels) tidak boleh kosong.');
  }

  const labels = raw.labels.map((item, idx) => validateLabel(item, idx));
  const seenLabelIds = new Set<string>();
  for (const label of labels) {
    if (seenLabelIds.has(label.id)) {
      throw new Error(`Metadata model tidak valid: ditemukan ID kelas duplikat "${label.id}".`);
    }
    seenLabelIds.add(label.id);
  }
  if (labels[0].id !== TRANSITION_LABEL_ID) {
    throw new Error(
      `Metadata model tidak valid: kelas indeks 0 wajib "${TRANSITION_LABEL_ID}" (ditemukan "${labels[0].id}").`
    );
  }
  if (labels.length < 2) {
    throw new Error('Metadata model tidak valid: minimal harus ada satu kelas isyarat selain __TRANSISI__.');
  }

  if (!isFiniteNumber(raw.temperature) || raw.temperature <= 0) {
    throw new Error('Metadata model tidak valid: temperature harus angka positif.');
  }
  if (!isFiniteNumber(raw.threshold) || raw.threshold <= 0 || raw.threshold > 1) {
    throw new Error('Metadata model tidak valid: threshold harus berada di rentang (0, 1].');
  }
  if (!isFiniteNumber(raw.emaAlpha) || raw.emaAlpha <= 0 || raw.emaAlpha > 1) {
    throw new Error('Metadata model tidak valid: emaAlpha harus berada di rentang (0, 1].');
  }
  if (!isFiniteNumber(raw.margin) || raw.margin < 0 || raw.margin > 1) {
    throw new Error('Metadata model tidak valid: margin harus berada di rentang [0, 1].');
  }
  if (!isFiniteNumber(raw.persistStrides) || !Number.isInteger(raw.persistStrides) || raw.persistStrides < 1) {
    throw new Error('Metadata model tidak valid: persistStrides harus bilangan bulat >= 1.');
  }
  if (
    !isFiniteNumber(raw.transitionUnlockProb) ||
    raw.transitionUnlockProb <= 0 ||
    raw.transitionUnlockProb > 1
  ) {
    throw new Error('Metadata model tidak valid: transitionUnlockProb harus berada di rentang (0, 1].');
  }

  if (!isPlainObject(raw.evalReport)) {
    throw new Error('Metadata model tidak valid: laporan evaluasi (evalReport) tidak ditemukan.');
  }
  const er = raw.evalReport;
  if (typeof er.splitMode !== 'string' || !VALID_SPLIT_MODES.has(er.splitMode as SplitMode)) {
    throw new Error(`Laporan evaluasi model tidak valid: splitMode "${String(er.splitMode)}".`);
  }
  if (typeof er.verdict !== 'string' || !VALID_VERDICTS.has(er.verdict as QualityVerdict)) {
    throw new Error(`Laporan evaluasi model tidak valid: verdict "${String(er.verdict)}".`);
  }
  if (
    !isFiniteNumber(er.macroF1) ||
    !isFiniteNumber(er.accuracy) ||
    !isFiniteNumber(er.ece) ||
    !isFiniteNumber(er.streamingTransitionFprPerMin) ||
    !Array.isArray(er.perClass) ||
    !Array.isArray(er.confusionMatrix) ||
    !Array.isArray(er.topConfusions) ||
    !Array.isArray(er.warnings)
  ) {
    throw new Error('Laporan evaluasi model tidak lengkap atau rusak.');
  }

  let referenceQM: [number, number, number, number] | null = null;
  if (raw.referenceQM !== undefined && raw.referenceQM !== null) {
    if (
      !Array.isArray(raw.referenceQM) ||
      raw.referenceQM.length !== 4 ||
      !raw.referenceQM.every((v) => isFiniteNumber(v))
    ) {
      throw new Error('Metadata model tidak valid: referenceQM harus berisi 4 angka valid.');
    }
    const q = raw.referenceQM as [number, number, number, number];
    const norm = Math.hypot(q[0], q[1], q[2], q[3]);
    if (norm > 1e-8) {
      referenceQM = [q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm];
    }
  }

  return {
    version: 1,
    featureSchema: FEATURE_SCHEMA_VERSION,
    trainedAt: raw.trainedAt,
    usesOrientation: raw.usesOrientation,
    referenceQM,
    labels,
    temperature: raw.temperature,
    threshold: raw.threshold,
    emaAlpha: raw.emaAlpha,
    margin: raw.margin,
    persistStrides: raw.persistStrides,
    transitionUnlockProb: raw.transitionUnlockProb,
    evalReport: er as unknown as EvalReport,
  };
}

export async function loadDataset(): Promise<SignaDatasetV1> {
  const stored = await idbGet<SignaDatasetV1>(TRAINING_DB_NAME, TRAINING_STORE, TRAINING_KEY);
  if (!stored || stored.featureSchema !== FEATURE_SCHEMA_VERSION || stored.version !== 1) {
    return createEmptyDataset();
  }
  return {
    version: 1,
    featureSchema: FEATURE_SCHEMA_VERSION,
    labels: ensureTransitionAtZero(Array.isArray(stored.labels) ? stored.labels : []),
    clips: Array.isArray(stored.clips) ? stored.clips : [],
  };
}

export async function saveDataset(ds: SignaDatasetV1): Promise<void> {
  const normalized: SignaDatasetV1 = {
    version: 1,
    featureSchema: FEATURE_SCHEMA_VERSION,
    labels: ensureTransitionAtZero(ds.labels),
    clips: ds.clips,
  };
  await idbPut(TRAINING_DB_NAME, TRAINING_STORE, TRAINING_KEY, normalized);
}

export function exportDatasetJson(ds: SignaDatasetV1): void {
  const normalized: SignaDatasetV1 = {
    version: 1,
    featureSchema: FEATURE_SCHEMA_VERSION,
    labels: ensureTransitionAtZero(ds.labels),
    clips: ds.clips,
  };
  const json = JSON.stringify(normalized, null, 2);
  const blob = new Blob([json], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
  a.href = url;
  a.download = `signa-dataset-${stamp}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function saveActiveModel(onnxBytes: ArrayBuffer, meta: SignaModelMeta): Promise<void> {
  const validMeta = validateModelMeta(meta);
  if (!(onnxBytes instanceof ArrayBuffer) || onnxBytes.byteLength === 0) {
    throw new Error('Berkas bobot model ONNX kosong atau tidak valid.');
  }
  await idbPut<StoredModelRecord>(MODEL_DB_NAME, MODEL_STORE, MODEL_KEY, {
    onnxBytes,
    meta: validMeta,
  });
}

export async function loadActiveModel(): Promise<{ onnxBytes: ArrayBuffer; meta: SignaModelMeta } | null> {
  const stored = await idbGet<StoredModelRecord>(MODEL_DB_NAME, MODEL_STORE, MODEL_KEY);
  if (!stored) return null;
  try {
    const meta = validateModelMeta(stored.meta);
    let onnxBytes: ArrayBuffer;
    if (stored.onnxBytes instanceof ArrayBuffer) {
      onnxBytes = stored.onnxBytes;
    } else if (ArrayBuffer.isView(stored.onnxBytes)) {
      const view = stored.onnxBytes as ArrayBufferView;
      onnxBytes = new Uint8Array(view.buffer, view.byteOffset, view.byteLength).slice().buffer;
    } else {
      return null;
    }
    if (onnxBytes.byteLength === 0) return null;
    return { onnxBytes, meta };
  } catch {
    return null;
  }
}

export async function clearActiveModel(): Promise<void> {
  await idbClear(MODEL_DB_NAME, MODEL_STORE);
}

export async function clearAiStorage(): Promise<void> {
  await Promise.all([
    idbClear(TRAINING_DB_NAME, TRAINING_STORE),
    idbClear(MODEL_DB_NAME, MODEL_STORE),
  ]);
}
