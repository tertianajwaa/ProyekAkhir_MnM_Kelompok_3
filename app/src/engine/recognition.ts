import * as THREE from 'three';
import {
  CalibrationData,
  CONFIDENCE_RATIO_MARGIN,
  Features,
  GestureEntry,
  RawFrame,
  RecognitionCandidate,
  SettingsData,
  STABLE_FINGER_SPAN_MAX,
  STABLE_FINGER_STD_MAX,
  STABLE_GYRO_MAX,
} from '../types/signa';

export const clamp = (v: number, a: number, b: number): number => Math.min(b, Math.max(a, v));

export function wrap180(a: number): number {
  let x = a;
  while (x > 180) x -= 360;
  while (x < -180) x += 360;
  return x;
}

export function isCalibrationComplete(kal: CalibrationData): boolean {
  return Array.isArray(kal.buka) && Array.isArray(kal.kepal);
}

//  ONE-EURO FILTER (halus saat diam, hampir nol lag saat bergerak cepat)
class OneEuro1D {
  private xPrev = 0;
  private dxPrev = 0;
  private initialized = false;

  constructor(
    private readonly minCutoff: number,
    private readonly beta: number,
    private readonly dCutoff: number
  ) {}

  private alpha(cutoff: number, dt: number): number {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }

  reset(): void {
    this.initialized = false;
    this.xPrev = 0;
    this.dxPrev = 0;
  }

  filter(x: number, dt: number): number {
    if (!this.initialized || dt <= 0) {
      this.xPrev = x;
      this.dxPrev = 0;
      this.initialized = true;
      return x;
    }
    const dx = (x - this.xPrev) / dt;
    const aD = this.alpha(this.dCutoff, dt);
    const dxHat = aD * dx + (1 - aD) * this.dxPrev;
    const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
    const aX = this.alpha(cutoff, dt);
    const xHat = aX * x + (1 - aX) * this.xPrev;
    this.xPrev = xHat;
    this.dxPrev = dxHat;
    return xHat;
  }
}

export class FingerOneEuroBank {
  private readonly filters: OneEuro1D[];

  constructor(minCutoff = 2.4, beta = 0.025, dCutoff = 1.0) {
    this.filters = Array.from({ length: 5 }, () => new OneEuro1D(minCutoff, beta, dCutoff));
  }

  reset(): void {
    this.filters.forEach((f) => f.reset());
  }

  filter(jari: number[], dtSec: number): number[] {
    const safeDt = clamp(dtSec, 0.005, 0.2);
    return jari.map((v, i) => clamp(this.filters[i].filter(v, safeDt), 0, 100));
  }
}

export function fingerPercent(i: number, rawVal: number, kal: CalibrationData): number {
  if (!isCalibrationComplete(kal) || !kal.buka || !kal.kepal) return 0;
  const span = kal.kepal[i] - kal.buka[i];
  if (Math.abs(span) < 1) return 0;
  return clamp(((rawVal - kal.buka[i]) * 100) / span, 0, 100);
}

export function extractFeatures(
  frame: RawFrame,
  kal: CalibrationData,
  set: SettingsData
): Features {
  const jari = frame.raw.map((v, i) => fingerPercent(i, v, kal));
  let r = wrap180(frame.r - (kal.roll0 || 0));
  let p = frame.p - (kal.pitch0 || 0);
  if (set.tukar) [r, p] = [p, r];
  if (set.balikRoll) r = -r;
  if (set.balikPitch) p = -p;
  return { jari, roll: r, pitch: p, gerak: frame.g, sumbu: frame.sumbu ?? null };
}

export function averageFeatures(list: Features[]): Features {
  const n = list.length || 1;
  const jari = [0, 0, 0, 0, 0];
  let sinR = 0;
  let cosR = 0;
  let pitch = 0;
  let gerak = 0;
  list.forEach((f) => {
    for (let i = 0; i < 5; i++) jari[i] += f.jari[i];
    sinR += Math.sin((f.roll * Math.PI) / 180);
    cosR += Math.cos((f.roll * Math.PI) / 180);
    pitch += f.pitch;
    gerak += f.gerak;
  });
  for (let i = 0; i < 5; i++) jari[i] /= n;
  const roll = (Math.atan2(sinR, cosR) * 180) / Math.PI;
  pitch /= n;
  gerak /= n;
  const withAxes = list.filter((f) => f.sumbu);
  const sumbu: [number, number, number] | null = withAxes.length
    ? [
        withAxes.reduce((t, f) => t + (f.sumbu?.[0] || 0), 0) / withAxes.length,
        withAxes.reduce((t, f) => t + (f.sumbu?.[1] || 0), 0) / withAxes.length,
        withAxes.reduce((t, f) => t + (f.sumbu?.[2] || 0), 0) / withAxes.length,
      ]
    : null;
  return { jari, roll, pitch, gerak, sumbu };
}

export interface WindowStability {
  stable: boolean;
  fingersStable: boolean;
  handStill: boolean;
  maxFingerStd: number;
  maxFingerSpan: number;
  avgGyro: number;
}

export function analyzeWindowStability(
  list: Features[],
  allowMovingHand = false
): WindowStability {
  const n = list.length;
  if (n < 2) {
    return {
      stable: false,
      fingersStable: false,
      handStill: false,
      maxFingerStd: 0,
      maxFingerSpan: 0,
      avgGyro: 0,
    };
  }

  let maxFingerStd = 0;
  let maxFingerSpan = 0;
  for (let i = 0; i < 5; i++) {
    let mean = 0;
    let mn = Infinity;
    let mx = -Infinity;
    for (let k = 0; k < n; k++) {
      const v = list[k].jari[i];
      mean += v;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    mean /= n;
    let variance = 0;
    for (let k = 0; k < n; k++) {
      const d = list[k].jari[i] - mean;
      variance += d * d;
    }
    const std = Math.sqrt(variance / n);
    if (std > maxFingerStd) maxFingerStd = std;
    const span = mx - mn;
    if (span > maxFingerSpan) maxFingerSpan = span;
  }

  const avgGyro = list.reduce((sum, f) => sum + f.gerak, 0) / n;
  const fingersStable =
    maxFingerStd <= STABLE_FINGER_STD_MAX && maxFingerSpan <= STABLE_FINGER_SPAN_MAX;
  const handStill = avgGyro <= STABLE_GYRO_MAX;
  const stable = fingersStable && (allowMovingHand || handStill);

  return { stable, fingersStable, handStill, maxFingerStd, maxFingerSpan, avgGyro };
}

export function averageRawFrames(frames: RawFrame[]): {
  raw: number[];
  roll: number;
  pitch: number;
} {
  const sum = [0, 0, 0, 0, 0];
  let sinR = 0;
  let cosR = 0;
  let p = 0;
  frames.forEach((f) => {
    for (let i = 0; i < 5; i++) sum[i] += f.raw[i];
    sinR += Math.sin((f.r * Math.PI) / 180);
    cosR += Math.cos((f.r * Math.PI) / 180);
    p += f.p;
  });
  return {
    raw: sum.map((v) => Math.round(v / frames.length)),
    roll: (Math.atan2(sinR, cosR) * 180) / Math.PI,
    pitch: p / frames.length,
  };
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = clamp(p * (sorted.length - 1), 0, sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(sorted.length - 1, lo + 1);
  const frac = idx - lo;
  return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
}

export function computeSweepCalibrationBounds(frames: RawFrame[]): {
  buka: number[];
  kepal: number[];
  roll: number;
  pitch: number;
} {
  if (frames.length < 10) {
    throw new Error('Data sapuan kalibrasi terlalu sedikit. Ulangi dengan sambungan stabil.');
  }
  const openCount = Math.max(3, Math.min(12, Math.floor(frames.length * 0.12)));
  const startSlice = frames.slice(0, openCount);
  const startAvg = averageRawFrames(startSlice);

  const buka: number[] = [];
  const kepal: number[] = [];

  for (let i = 0; i < 5; i++) {
    const vals = frames.map((f) => f.raw[i]).sort((a, b) => a - b);
    const p05 = Math.round(percentile(vals, 0.05));
    const p95 = Math.round(percentile(vals, 0.95));
    if (Math.abs(startAvg.raw[i] - p05) <= Math.abs(startAvg.raw[i] - p95)) {
      buka.push(p05);
      kepal.push(p95);
    } else {
      buka.push(p95);
      kepal.push(p05);
    }
  }

  return { buka, kepal, roll: startAvg.roll, pitch: startAvg.pitch };
}

export const toQuat = (a: [number, number, number, number]): THREE.Quaternion =>
  new THREE.Quaternion(a[1], a[2], a[3], a[0]);

export function computeAxisRates(
  prev: RawFrame | null,
  curr: RawFrame,
  qM?: [number, number, number, number] | null,
  dtSec = 0.04
): [number, number, number] | null {
  if (!prev || !prev.q || !curr.q) return null;
  const safeDt = clamp(dtSec, 0.008, 0.2);
  const d = toQuat(prev.q).conjugate().multiply(toQuat(curr.q));
  const k = ((d.w < 0 ? -2 : 2) * (180 / Math.PI)) / safeDt;
  const v = new THREE.Vector3(d.x * k, d.y * k, d.z * k);
  if (qM) v.applyQuaternion(toQuat(qM));
  return [Math.abs(v.x), Math.abs(v.y), Math.abs(v.z)];
}

export function averageQuat(frames: RawFrame[]): [number, number, number, number] {
  const list = frames.map((f) => f.q).filter((q): q is [number, number, number, number] => !!q);
  if (list.length < 5) {
    throw new Error('Data orientasi belum terbaca. Pastikan perangkat tersambung stabil lalu coba lagi.');
  }
  const first = list[0];
  const h: [number, number, number, number] = [0, 0, 0, 0];
  list.forEach((q) => {
    const sign = q[0] * first[0] + q[1] * first[1] + q[2] * first[2] + q[3] * first[3] < 0 ? -1 : 1;
    for (let i = 0; i < 4; i++) h[i] += q[i] * sign;
  });
  const norm = Math.hypot(...h) || 1;
  return [h[0] / norm, h[1] / norm, h[2] / norm, h[3] / norm];
}

export function rotationAxisBetween(
  q0: [number, number, number, number],
  q1: [number, number, number, number],
  moveName: string
): THREE.Vector3 {
  const d = toQuat(q0).conjugate().multiply(toQuat(q1));
  if (d.w < 0) d.set(-d.x, -d.y, -d.z, -d.w);
  const angle = (2 * Math.acos(Math.min(1, d.w)) * 180) / Math.PI;
  if (angle < 25) {
    throw new Error(`Gerakan "${moveName}" terlalu kecil. Miringkan sekitar 45 derajat, lalu ulangi.`);
  }
  return new THREE.Vector3(d.x, d.y, d.z).normalize();
}

//  STATIC GESTURE SCORING (Weighted RMS + Multi-Prototype + Ratio Test)
interface PrototypeScore {
  eligible: boolean;
  rms: number;
  maks: number;
  skor: number;
}

function scoreAgainstPrototype(
  proto: {
    jari: number[];
    roll: number;
    pitch: number;
    gerak: number;
    sumbu?: number[] | null;
  },
  g: GestureEntry,
  f: Features,
  mpuAvailable: boolean,
  set: SettingsData
): PrototypeScore {
  const skala = set.skala / 100;
  let fingerMax = 0;
  let fingerSq = 0;
  for (let i = 0; i < 5; i++) {
    const r = Math.abs(f.jari[i] - proto.jari[i]) / Math.max(1, g.tolJari[i] * skala);
    if (r > fingerMax) fingerMax = r;
    fingerSq += r * r;
  }
  const fingerMeanSq = fingerSq / 5;
  let maks = fingerMax;

  if (g.pakaiMPU && mpuAvailable && set.pakaiMPU) {
    const tolS = Math.max(1, g.tolSudut * skala);
    const tolG = Math.max(1, g.tolGerak * skala);
    const rR = Math.abs(wrap180(f.roll - proto.roll)) / tolS;
    const rP = Math.abs(f.pitch - proto.pitch) / tolS;
    const rG = Math.min(2.5, Math.abs(f.gerak - proto.gerak) / tolG);
    const orientMax = Math.max(rR, rP);
    const orientMeanSq = (rR * rR + rP * rP) / 2;
    maks = Math.max(maks, orientMax, rG);

    if (proto.sumbu && g.tolSumbu && f.sumbu) {
      let axisSq = 0;
      for (let i = 0; i < 3; i++) {
        const rS = Math.min(
          2.5,
          Math.abs(f.sumbu[i] - proto.sumbu[i]) / Math.max(1, g.tolSumbu[i] * skala)
        );
        axisSq += rS * rS;
      }
      const axisMeanSq = axisSq / 3;
      const rms = Math.sqrt(
        0.56 * fingerMeanSq + 0.26 * orientMeanSq + 0.08 * rG * rG + 0.1 * axisMeanSq
      );
      const eligible = fingerMax <= 1.12 && orientMax <= 1.2 && rms <= 1.0;
      return { eligible, rms, maks, skor: rms * rms };
    }

    const rms = Math.sqrt(0.62 * fingerMeanSq + 0.28 * orientMeanSq + 0.1 * rG * rG);
    const eligible = fingerMax <= 1.12 && orientMax <= 1.2 && rms <= 1.0;
    return { eligible, rms, maks, skor: rms * rms };
  }

  const rms = Math.sqrt(fingerMeanSq);
  const eligible = fingerMax <= 1.12 && rms <= 1.0;
  return { eligible, rms, maks, skor: rms * rms };
}

export function scoreStaticGesture(
  g: GestureEntry,
  f: Features,
  mpuAvailable: boolean,
  set: SettingsData
): PrototypeScore {
  const centroid = scoreAgainstPrototype(g, g, f, mpuAvailable, set);
  if (!g.sampelStatis || g.sampelStatis.length === 0) {
    return centroid;
  }

  let nearest = centroid;
  for (const sample of g.sampelStatis) {
    const s = scoreAgainstPrototype(sample, g, f, mpuAvailable, set);
    if (s.rms < nearest.rms) nearest = s;
  }

  const blendedRms = Math.min(centroid.rms, 0.35 * centroid.rms + 0.65 * nearest.rms);
  const eligible = (centroid.eligible || nearest.eligible) && blendedRms <= 1.0;
  return {
    eligible,
    rms: blendedRms,
    maks: Math.min(centroid.maks, nearest.maks),
    skor: blendedRms * blendedRms,
  };
}

export interface StaticMatchResult {
  cocok: GestureEntry | null;
  terdekat: GestureEntry | null;
  rasioTerdekat: number;
  ambiguous: boolean;
  runnerUp: GestureEntry | null;
  topK: RecognitionCandidate[];
}

export function matchStaticGesture(
  f: Features,
  kamus: GestureEntry[],
  mpuAvailable: boolean,
  set: SettingsData,
  excludeId?: string
): StaticMatchResult {
  const scored: Array<{ gesture: GestureEntry; res: PrototypeScore }> = [];
  for (const g of kamus) {
    if (g.id === excludeId || g.dinamis) continue;
    scored.push({ gesture: g, res: scoreStaticGesture(g, f, mpuAvailable, set) });
  }

  scored.sort((a, b) => a.res.rms - b.res.rms);
  const topK: RecognitionCandidate[] = scored.slice(0, 3).map((item) => ({
    gesture: item.gesture,
    distance: item.res.rms,
    confidence: clamp(1 - item.res.rms / 1.5, 0, 1),
  }));

  const first = scored[0];
  const second = scored[1];
  if (!first) {
    return {
      cocok: null,
      terdekat: null,
      rasioTerdekat: Infinity,
      ambiguous: false,
      runnerUp: null,
      topK: [],
    };
  }

  const ratioMarginOk =
    !second ||
    !second.res.eligible ||
    first.res.rms <= 0.15 ||
    second.res.rms / Math.max(first.res.rms, 1e-6) >= CONFIDENCE_RATIO_MARGIN;

  const ambiguous = first.res.eligible && !ratioMarginOk;
  const cocok = first.res.eligible && ratioMarginOk ? first.gesture : null;

  return {
    cocok,
    terdekat: first.gesture,
    rasioTerdekat: first.res.rms,
    ambiguous,
    runnerUp: second ? second.gesture : null,
    topK,
  };
}

//  DYNAMIC GESTURE TRAJECTORY (Multi-Template Weighted DTW)
const N_POINTS = 20;
const GYRO_THRESHOLD = 40;
const PUSH_THRESHOLD = 0.18;

export const isMovingFrame = (fr: RawFrame): boolean =>
  fr.g > GYRO_THRESHOLD || Math.hypot(...(fr.a || [0, 0, 0])) > PUSH_THRESHOLD;

export function sliceMotionSegment(frames: RawFrame[]): RawFrame[] | null {
  let start = -1;
  let end = -1;
  frames.forEach((f, i) => {
    if (isMovingFrame(f)) {
      if (start < 0) start = i;
      end = i;
    }
  });
  if (start < 0 || end - start < 4) return null;
  const sliced = frames.slice(Math.max(0, start - 2), end + 3);
  if (!sliced.every((f) => !!f.q)) return null;

  // tolak kedutan mikro
  const invStart = toQuat(sliced[0].q!).conjugate();
  let maxRotDeg = 0;
  let maxPush = 0;
  let maxRawSwing = 0;
  for (let i = 1; i < sliced.length; i++) {
    const d = invStart.clone().multiply(toQuat(sliced[i].q!));
    if (d.w < 0) d.set(-d.x, -d.y, -d.z, -d.w);
    const deg = (2 * Math.acos(Math.min(1, d.w)) * 180) / Math.PI;
    if (deg > maxRotDeg) maxRotDeg = deg;
    const push = Math.hypot(...(sliced[i].a || [0, 0, 0]));
    if (push > maxPush) maxPush = push;
    for (let k = 0; k < 5; k++) {
      const sw = Math.abs(sliced[i].raw[k] - sliced[0].raw[k]);
      if (sw > maxRawSwing) maxRawSwing = sw;
    }
  }
  if (maxRotDeg < 15 && maxPush < 0.22 && maxRawSwing < 180) return null;

  return sliced;
}

export function buildTrajectoryPath(
  frames: RawFrame[],
  kal: CalibrationData,
  set: SettingsData
): number[][] {
  const mapQ = kal.qM ? toQuat(kal.qM) : new THREE.Quaternion();
  const invStart = toQuat(frames[0].q!).conjugate();
  const points = frames.map((fr) => {
    const d = invStart.clone().multiply(toQuat(fr.q!));
    if (d.w < 0) d.set(-d.x, -d.y, -d.z, -d.w);
    const s = Math.sqrt(Math.max(0, 1 - d.w * d.w));
    const angle = (2 * Math.acos(Math.min(1, d.w)) * 180) / Math.PI;
    const rot = new THREE.Vector3(d.x, d.y, d.z)
      .multiplyScalar(s > 1e-6 ? angle / s : 0)
      .applyQuaternion(mapQ);
    const push = new THREE.Vector3(...(fr.a || [0, 0, 0]))
      .multiplyScalar(100)
      .applyQuaternion(mapQ);
    return [...extractFeatures(fr, kal, set).jari, rot.x, rot.y, rot.z, push.x, push.y, push.z];
  });
  return Array.from({ length: N_POINTS }, (_, i) => {
    const p = (i * (points.length - 1)) / (N_POINTS - 1);
    const a = Math.floor(p);
    const b = Math.min(points.length - 1, a + 1);
    const t = p - a;
    return points[a].map((v, k) => Math.round((v + (points[b][k] - v) * t) * 10) / 10);
  });
}

function pointDistance(a: number[], b: number[]): number {
  let jari = 0;
  let putar = 0;
  let dorong = 0;
  for (let i = 0; i < 5; i++) jari += (((a[i] - b[i]) / 28) ** 2) / 5;
  for (let i = 5; i < 8; i++) putar += (((a[i] - b[i]) / 30) ** 2) / 3;
  for (let i = 8; i < 11; i++) dorong += (((a[i] - b[i]) / 38) ** 2) / 3;
  return Math.sqrt(0.5 * jari + 0.35 * putar + 0.15 * dorong);
}

export function dtwDistance(a: number[][], b: number[][]): number {
  const D = a.map(() => new Array<number>(b.length).fill(Infinity));
  const L = a.map(() => new Array<number>(b.length).fill(1));
  for (let i = 0; i < a.length; i++) {
    for (let j = Math.max(0, i - 4); j <= Math.min(b.length - 1, i + 4); j++) {
      const c = pointDistance(a[i], b[j]);
      if (!i && !j) {
        D[0][0] = c;
        continue;
      }
      let best = Infinity;
      let len = 0;
      [
        [i - 1, j - 1],
        [i - 1, j],
        [i, j - 1],
      ].forEach(([x, y]) => {
        if (x >= 0 && y >= 0 && D[x][y] < best) {
          best = D[x][y];
          len = L[x][y];
        }
      });
      D[i][j] = best + c;
      L[i][j] = len + 1;
    }
  }
  return D[a.length - 1][b.length - 1] / L[a.length - 1][b.length - 1];
}

export function attachDynamicTemplate(
  g: GestureEntry,
  recordings: RawFrame[][],
  kal: CalibrationData,
  set: SettingsData,
  approxFrameDtSec = 0.02
): void {
  const slices = recordings.map(sliceMotionSegment).filter((s): s is RawFrame[] => !!s);
  if (slices.length < 2) return;
  const paths = slices.map((s) => buildTrajectoryPath(s, kal, set));
  const meanPath = paths[0].map((pt, i) =>
    pt.map(
      (_, k) =>
        Math.round((paths.reduce((sum, path) => sum + path[i][k], 0) * 10) / paths.length) / 10
    )
  );
  const spread = Math.max(...paths.map((p) => dtwDistance(p, meanPath)));
  const startFeat = averageFeatures(slices.map((s) => extractFeatures(s[0], kal, set)));
  const peak = (k: number) =>
    meanPath.reduce((m, pt) => (Math.abs(pt[k]) > Math.abs(m) ? pt[k] : m), 0);

  Object.assign(g, {
    dinamis: true,
    jalur: meanPath,
    jalurSampel: paths,
    batas: Math.min(1.25, Math.max(0.68, spread * 1.4)),
    awal: { roll: Math.round(startFeat.roll), pitch: Math.round(startFeat.pitch) },
    ringkas: {
      putar: [5, 6, 7].map((k) => Math.round(peak(k))),
      dorong: Math.max(...meanPath.map((t) => Math.hypot(t[8], t[9], t[10]))) / 100,
      lama: (slices.reduce((sum, s) => sum + s.length, 0) / slices.length) * approxFrameDtSec,
    },
  });
}

export interface DynamicMatchResult {
  cocok: GestureEntry | null;
  dekat: GestureEntry | null;
  ambiguous: boolean;
  topK: RecognitionCandidate[];
}

export function matchDynamicGesture(
  path: number[][],
  startFeat: Features,
  kamus: GestureEntry[],
  set: SettingsData,
  excludeId?: string
): DynamicMatchResult {
  const skala = set.skala / 100;
  const scored: Array<{ gesture: GestureEntry; d: number; poseMatch: boolean }> = [];

  kamus.forEach((g) => {
    if (!g.dinamis || !g.jalur || !g.batas || !g.awal || g.id === excludeId) return;
    const templates = g.jalurSampel && g.jalurSampel.length > 0 ? [g.jalur, ...g.jalurSampel] : [g.jalur];
    let minRaw = Infinity;
    for (const tpl of templates) {
      const dist = dtwDistance(path, tpl);
      if (dist < minRaw) minRaw = dist;
    }
    const d = minRaw / g.batas;
    const poseMatch =
      !set.pakaiMPU ||
      (Math.abs(wrap180(startFeat.roll - g.awal.roll)) <= 60 * skala &&
        Math.abs(startFeat.pitch - g.awal.pitch) <= 60 * skala);
    scored.push({ gesture: g, d, poseMatch });
  });

  scored.sort((a, b) => a.d - b.d);
  const topK: RecognitionCandidate[] = scored.slice(0, 3).map((item) => ({
    gesture: item.gesture,
    distance: item.d,
    confidence: clamp(1 - item.d / (1.5 * skala), 0, 1),
  }));

  const eligible = scored.filter((item) => item.poseMatch && item.d <= skala);
  const first = eligible[0];
  const second = eligible[1];

  const marginOk =
    !first ||
    !second ||
    first.d <= 0.22 * skala ||
    second.d / Math.max(first.d, 1e-6) >= 1.12;

  return {
    cocok: first && marginOk ? first.gesture : null,
    dekat: scored[0] ? scored[0].gesture : null,
    ambiguous: Boolean(first && !marginOk),
    topK,
  };
}

export function toleranceLabel(v: number): string {
  const label = v < 90 ? 'Ketat' : v <= 110 ? 'Normal' : v <= 150 ? 'Longgar' : 'Sangat longgar';
  return `${label} (${v}%)`;
}
