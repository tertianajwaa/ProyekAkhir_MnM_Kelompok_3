import { EngineMode } from './ai';

export type TabId = 'live' | 'kalibrasi' | 'kamus' | 'latih' | 'pengaturan';
export type SourceKind = 'serial' | 'demo' | null;
export type View3DMode = 'dual' | 'physical' | 'twin';
export type CalStepId = 'gyro' | 'arah' | 'buka' | 'kepal';
export type SpeechMode = 'antre' | 'klausa' | 'langsung';

export const FINGER_NAMES = ['Jempol', 'Telunjuk', 'Tengah', 'Manis', 'Kelingking'] as const;
export const FINGER_COLORS = ['#0B1A2B', '#123659', '#0E558B', '#0A74C2', '#3399DE'] as const;
export const STORAGE_KEY = 'sarungTanganBisindo.v1';

// Mode cepat (Tahap 1): jendela stabilitas pendek untuk respons ~250-350 ms
export const WINDOW_MS = 220;
export const WINDOW_LEGACY_MS = 900;
export const HOLD_MS = 150;
export const HOLD_LEGACY_MS = 380;
export const RECORD_MS = 1800;
export const RECORD_REPS = 5;
export const CAL_MS = 2000;

// Gerbang stabilitas & transisi
export const STABLE_FINGER_STD_MAX = 4.5;
export const STABLE_FINGER_SPAN_MAX = 14;
export const STABLE_GYRO_MAX = 32;
export const TRANSITION_RESET_MS = 160;
export const DYNAMIC_END_QUIET_MS = 220;
export const DYNAMIC_POST_HOLD_MS = 450;
export const DYNAMIC_MISS_HOLD_MS = 350;
export const CONFIDENCE_RATIO_MARGIN = 1.15;
export const DEFAULT_CLAUSE_PAUSE_MS = 950;
export const MAX_CLAUSE_WORDS = 6;

export const TOL_JARI_MIN = 20;
export const MARGIN_JARI = 12;
export const TOL_SUDUT_MIN = 25;
export const MARGIN_SUDUT = 10;
export const TOL_GERAK_MIN = 40;
export const MARGIN_GERAK = 25;
export const DIFF_GOOD = 300;
export const DIFF_FAIR = 150;

export interface RawFrame {
  raw: number[];
  r: number;
  p: number;
  g: number;
  mpu: boolean;
  q: [number, number, number, number] | null;
  a?: [number, number, number] | null;
  sumbu?: [number, number, number] | null;
}

export interface Features {
  jari: number[];
  roll: number;
  pitch: number;
  gerak: number;
  sumbu: [number, number, number] | null;
}

export interface CalibrationData {
  buka: number[] | null;
  kepal: number[] | null;
  roll0: number;
  pitch0: number;
  qM?: [number, number, number, number] | null;
}

export interface GestureEntry {
  id: string;
  nama: string;
  ucapan: string;
  jari: number[];
  tolJari: number[];
  roll: number;
  pitch: number;
  tolSudut: number;
  gerak: number;
  tolGerak: number;
  pakaiMPU: boolean;
  contoh?: boolean;
  sumbu?: number[];
  tolSumbu?: number[];
  sampelStatis?: Features[];
  dinamis?: boolean;
  jalur?: number[][];
  jalurSampel?: number[][][];
  batas?: number;
  awal?: { roll: number; pitch: number };
  ringkas?: { putar: number[]; dorong: number; lama: number };
}

export interface RecognitionCandidate {
  gesture: GestureEntry;
  distance: number;
  confidence: number;
}

export interface CalibrationProfile {
  id: string;
  nama: string;
  kal: CalibrationData;
  updatedAt: string;
}

export interface SettingsData {
  skala: number;
  suara: boolean;
  kecepatan: number;
  namaSuara: string;
  modeSuara: SpeechMode;
  jedaKlausaMs: number;
  modeCepat: boolean;
  balikRoll: boolean;
  balikPitch: boolean;
  tukar: boolean;
  pakaiMPU: boolean;
  engineMode: EngineMode;
  lockOrientationQM: boolean;
  useModelReferenceQM: boolean;
  teksBesar: boolean;
  kursor: boolean;
}

export interface PersistedData {
  kal: CalibrationData;
  kalProfil?: CalibrationProfile[];
  kalProfilAktif?: string;
  kamus: GestureEntry[];
  set: SettingsData;
}

export interface DemoState {
  jari: [number, number, number, number, number];
  roll: number;
  pitch: number;
  lambai: number;
}

export interface OverlayState {
  open: boolean;
  langkah: string;
  judul: string;
  angka: string | number;
  info: string;
  progres: boolean;
  progresPct: number;
  ok: boolean;
  batal: boolean;
}

export interface ToastState {
  open: boolean;
  teks: string;
  jenis: 'info' | 'sukses' | 'error';
}

export interface SerialInfoGyro {
  info: 'gyro';
  ok?: number;
  mpu?: number;
}

export const DEFAULT_DATA: PersistedData = {
  kal: { buka: null, kepal: null, roll0: 0, pitch0: 0 },
  kalProfil: [],
  kalProfilAktif: '',
  kamus: [],
  set: {
    skala: 100,
    suara: true,
    kecepatan: 1,
    namaSuara: '',
    modeSuara: 'antre',
    jedaKlausaMs: DEFAULT_CLAUSE_PAUSE_MS,
    modeCepat: true,
    balikRoll: false,
    balikPitch: false,
    tukar: false,
    pakaiMPU: true,
    engineMode: 'otomatis',
    lockOrientationQM: true,
    useModelReferenceQM: true,
    teksBesar: false,
    kursor: false,
  },
};

export interface DemoPreset {
  id: string;
  label: string;
  jari: [number, number, number, number, number];
  roll: number;
  pitch: number;
  lambai: number;
}

export const DEMO_PRESETS: DemoPreset[] = [
  { id: 'buka', label: 'Buka Penuh', jari: [0, 0, 0, 0, 0], roll: 0, pitch: 0, lambai: 0 },
  { id: 'kepal', label: 'Kepal', jari: [100, 100, 100, 100, 100], roll: 0, pitch: 0, lambai: 0 },
  { id: 'sapa', label: 'Sapa / Halo', jari: [0, 0, 0, 0, 0], roll: 8, pitch: -6, lambai: 22 },
  { id: 'bagus', label: 'Bagus', jari: [0, 100, 100, 100, 100], roll: -35, pitch: 0, lambai: 0 },
  { id: 'tunjuk', label: 'Tunjuk', jari: [100, 0, 100, 100, 100], roll: 0, pitch: -10, lambai: 0 },
  { id: 'dua', label: 'Damai / Dua', jari: [100, 0, 0, 100, 100], roll: 0, pitch: 0, lambai: 0 },
];
