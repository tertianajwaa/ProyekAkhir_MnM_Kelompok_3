import { DEFAULT_DATA, GestureEntry, PersistedData, STORAGE_KEY } from '../types/signa';

export function makeGestureId(): string {
  return 'g' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
}

export function loadPersistedData(): PersistedData {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return structuredClone(DEFAULT_DATA);
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return structuredClone(DEFAULT_DATA);
    return {
      kal: { ...DEFAULT_DATA.kal, ...(parsed.kal || {}) },
      kalProfil: Array.isArray(parsed.kalProfil) ? parsed.kalProfil : [],
      kalProfilAktif: typeof parsed.kalProfilAktif === 'string' ? parsed.kalProfilAktif : '',
      kamus: Array.isArray(parsed.kamus) ? parsed.kamus : [],
      set: { ...DEFAULT_DATA.set, ...(parsed.set || {}) },
    };
  } catch {
    return structuredClone(DEFAULT_DATA);
  }
}

export function savePersistedData(data: PersistedData): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
  } catch {
    /* ignore storage quota errors */
  }
}

export function clearPersistedData(): void {
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    /* ignore */
  }
}

export function exportDictionaryJson(data: PersistedData): void {
  const payload = JSON.stringify({ versi: 1, kamus: data.kamus, kal: data.kal }, null, 2);
  const blob = new Blob([payload], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'kamus-bisindo.json';
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export function parseImportedDictionary(text: string): {
  kamus: GestureEntry[];
  kal: PersistedData['kal'] | null;
} {
  const d = JSON.parse(text);
  if (!d || !Array.isArray(d.kamus)) throw new Error('Format file tidak valid.');
  const valid: GestureEntry[] = d.kamus
    .filter(
      (g: unknown): g is GestureEntry =>
        !!g &&
        typeof g === 'object' &&
        typeof (g as GestureEntry).nama === 'string' &&
        Array.isArray((g as GestureEntry).jari) &&
        (g as GestureEntry).jari.length === 5 &&
        Array.isArray((g as GestureEntry).tolJari)
    )
    .map((g: GestureEntry) => ({ ...g, id: g.id || makeGestureId() }));

  const kal =
    d.kal && Array.isArray(d.kal.buka) && Array.isArray(d.kal.kepal) ? d.kal : null;
  return { kamus: valid, kal };
}

export function createSampleGestures(): GestureEntry[] {
  const samples: Array<[string, string, number[]]> = [
    ['Halo', 'Halo', [0, 0, 0, 0, 0]],
    ['Bagus', 'Bagus sekali', [0, 100, 100, 100, 100]],
    ['Satu', 'Satu', [100, 0, 100, 100, 100]],
    ['Dua', 'Dua', [100, 0, 0, 100, 100]],
    ['Saya', 'Saya', [100, 100, 100, 100, 0]],
  ];
  return samples.map(([nama, ucapan, jari]) => ({
    id: makeGestureId(),
    nama,
    ucapan,
    jari,
    tolJari: [25, 25, 25, 25, 25],
    roll: 0,
    pitch: 0,
    tolSudut: 30,
    gerak: 0,
    tolGerak: 60,
    pakaiMPU: false,
    contoh: true,
  }));
}
