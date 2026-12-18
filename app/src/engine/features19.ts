import { RawFrame } from '../types/signa';
import {
  ClipQuality,
  CompactFrame,
  FEATURE_CHANNELS,
  GestureKind,
  TARGET_HZ,
  WINDOW_FRAMES,
} from '../types/ai';

const RAD_TO_DEG = 180 / Math.PI;
const DT_TARGET_MS = 1000 / TARGET_HZ; // 20 ms
const DT_TARGET_SEC = DT_TARGET_MS / 1000; // 0.02 s

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function normalizeQuat(q: [number, number, number, number]): [number, number, number, number] {
  const n = Math.hypot(q[0], q[1], q[2], q[3]);
  if (n < 1e-8) return [1, 0, 0, 0];
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

function rotateVecByQuat(
  v: [number, number, number],
  q: [number, number, number, number] | null | undefined
): [number, number, number] {
  if (!q) return v;
  const [w, qx, qy, qz] = normalizeQuat(q);
  const [vx, vy, vz] = v;
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + w * tx + (qy * tz - qz * ty),
    vy + w * ty + (qz * tx - qx * tz),
    vz + w * tz + (qx * ty - qy * tx),
  ];
}

function gravityInSensorFrame(q: [number, number, number, number]): [number, number, number] {
  const [qw, qx, qy, qz] = normalizeQuat(q);
  return [
    2 * (qx * qz - qw * qy),
    2 * (qw * qx + qy * qz),
    qw * qw - qx * qx - qy * qy + qz * qz,
  ];
}

function signedAngularVelDegPerSec(
  qPrev: [number, number, number, number],
  qCurr: [number, number, number, number],
  dtSec: number
): [number, number, number] {
  const [pw, px, py, pz] = normalizeQuat(qPrev);
  const [cw, cx, cy, cz] = normalizeQuat(qCurr);
  // d = conj(qPrev) * qCurr
  let dw = pw * cw + px * cx + py * cy + pz * cz;
  let dx = pw * cx - px * cw - py * cz + pz * cy;
  let dy = pw * cy + px * cz - py * cw - pz * cx;
  let dz = pw * cz - px * cy + py * cx - pz * cw;
  if (dw < 0) {
    dw = -dw;
    dx = -dx;
    dy = -dy;
    dz = -dz;
  }
  const s = Math.hypot(dx, dy, dz);
  if (s < 1e-7 || dtSec <= 0) return [0, 0, 0];
  const angleDeg = 2 * Math.atan2(s, dw) * RAD_TO_DEG;
  const scale = angleDeg / dtSec / s;
  return [dx * scale, dy * scale, dz * scale];
}

export function toCompactFrame(
  frame: RawFrame,
  jari: number[],
  tMs: number
): CompactFrame {
  return {
    tMs: Math.round(tMs * 10) / 10,
    jari: [
      Math.round(clamp(jari[0] ?? 0, 0, 100) * 10) / 10,
      Math.round(clamp(jari[1] ?? 0, 0, 100) * 10) / 10,
      Math.round(clamp(jari[2] ?? 0, 0, 100) * 10) / 10,
      Math.round(clamp(jari[3] ?? 0, 0, 100) * 10) / 10,
      Math.round(clamp(jari[4] ?? 0, 0, 100) * 10) / 10,
    ],
    q: frame.q ? normalizeQuat(frame.q) : null,
    a: frame.a ? [frame.a[0], frame.a[1], frame.a[2]] : null,
    g: Number.isFinite(frame.g) ? Math.round(frame.g * 10) / 10 : 0,
  };
}

export function resampleClipTo50Hz(frames: CompactFrame[]): CompactFrame[] {
  if (frames.length === 0) return [];
  if (frames.length === 1) {
    const f = frames[0];
    return [{ ...f, tMs: 0, jari: [...f.jari], q: f.q ? normalizeQuat(f.q) : null, a: f.a ? [...f.a] : null }];
  }

  // Ensure monotonic sorted timestamps shifted to start at 0
  const sorted = [...frames].sort((a, b) => a.tMs - b.tMs);
  const t0 = sorted[0].tMs;
  const duration = Math.max(0, sorted[sorted.length - 1].tMs - t0);
  const count = Math.max(2, Math.floor(duration / DT_TARGET_MS) + 1);
  const out: CompactFrame[] = [];

  let idx = 0;
  for (let k = 0; k < count; k++) {
    const targetT = k * DT_TARGET_MS;
    while (idx < sorted.length - 2 && sorted[idx + 1].tMs - t0 < targetT) {
      idx++;
    }
    const f0 = sorted[idx];
    const f1 = sorted[Math.min(sorted.length - 1, idx + 1)];
    const tA = f0.tMs - t0;
    const tB = f1.tMs - t0;
    const span = tB - tA;
    const alpha = span > 1e-6 ? clamp((targetT - tA) / span, 0, 1) : 0;

    const jari: [number, number, number, number, number] = [0, 0, 0, 0, 0];
    for (let j = 0; j < 5; j++) {
      jari[j] = f0.jari[j] + (f1.jari[j] - f0.jari[j]) * alpha;
    }

    let q: [number, number, number, number] | null = null;
    if (f0.q && f1.q) {
      const q0 = normalizeQuat(f0.q);
      const q1 = normalizeQuat(f1.q);
      const dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
      const sign = dot < 0 ? -1 : 1;
      q = normalizeQuat([
        q0[0] + (q1[0] * sign - q0[0]) * alpha,
        q0[1] + (q1[1] * sign - q0[1]) * alpha,
        q0[2] + (q1[2] * sign - q0[2]) * alpha,
        q0[3] + (q1[3] * sign - q0[3]) * alpha,
      ]);
    } else if (f0.q) {
      q = normalizeQuat(f0.q);
    } else if (f1.q) {
      q = normalizeQuat(f1.q);
    }

    let a: [number, number, number] | null = null;
    if (f0.a && f1.a) {
      a = [
        f0.a[0] + (f1.a[0] - f0.a[0]) * alpha,
        f0.a[1] + (f1.a[1] - f0.a[1]) * alpha,
        f0.a[2] + (f1.a[2] - f0.a[2]) * alpha,
      ];
    } else if (f0.a) {
      a = [...f0.a];
    } else if (f1.a) {
      a = [...f1.a];
    }

    const g = f0.g + (f1.g - f0.g) * alpha;
    out.push({ tMs: targetT, jari, q, a, g });
  }
  return out;
}

export function extractWindow19x50(
  frames50Hz: CompactFrame[],
  qM: [number, number, number, number] | null | undefined,
  startIdx = 0
): Float32Array {
  const out = new Float32Array(FEATURE_CHANNELS * WINDOW_FRAMES);
  if (frames50Hz.length === 0) return out;

  const qMap = qM ? normalizeQuat(qM) : null;
  const n = frames50Hz.length;

  for (let t = 0; t < WINDOW_FRAMES; t++) {
    const idxCurr = clamp(startIdx + t, 0, n - 1);
    const idxPrev = clamp(startIdx + t - 1, 0, n - 1);
    const curr = frames50Hz[idxCurr];
    const prev = frames50Hz[idxPrev];

    // Channels 0..4: Calibrated finger flex [0, 1]
    for (let i = 0; i < 5; i++) {
      out[i * WINDOW_FRAMES + t] = clamp(curr.jari[i] / 100, 0, 1);
    }

    // Channels 5..9: Finger flex velocity [-1, 1]
    for (let i = 0; i < 5; i++) {
      const vel = t === 0 && idxCurr === idxPrev
        ? 0
        : (curr.jari[i] - prev.jari[i]) / (DT_TARGET_SEC * 250);
      out[(5 + i) * WINDOW_FRAMES + t] = clamp(vel, -1, 1);
    }

    // Channels 10..12: Gravity vector in calibrated hand frame [-1, 1]
    if (curr.q) {
      const gHand = rotateVecByQuat(gravityInSensorFrame(curr.q), qMap);
      out[10 * WINDOW_FRAMES + t] = clamp(gHand[0], -1, 1);
      out[11 * WINDOW_FRAMES + t] = clamp(gHand[1], -1, 1);
      out[12 * WINDOW_FRAMES + t] = clamp(gHand[2], -1, 1);
    }

    // Channels 13..15: Signed angular velocity in calibrated hand frame [-1, 1]
    if (curr.q && prev.q && !(t === 0 && idxCurr === idxPrev)) {
      const wSensor = signedAngularVelDegPerSec(prev.q, curr.q, DT_TARGET_SEC);
      const wHand = rotateVecByQuat(wSensor, qMap);
      out[13 * WINDOW_FRAMES + t] = clamp(wHand[0] / 300, -1, 1);
      out[14 * WINDOW_FRAMES + t] = clamp(wHand[1] / 300, -1, 1);
      out[15 * WINDOW_FRAMES + t] = clamp(wHand[2] / 300, -1, 1);
    }

    // Channels 16..18: Linear acceleration in calibrated hand frame [-1, 1]
    if (curr.a) {
      const aHand = rotateVecByQuat(curr.a, qMap);
      out[16 * WINDOW_FRAMES + t] = clamp(aHand[0] / 1.5, -1, 1);
      out[17 * WINDOW_FRAMES + t] = clamp(aHand[1] / 1.5, -1, 1);
      out[18 * WINDOW_FRAMES + t] = clamp(aHand[2] / 1.5, -1, 1);
    }
  }

  return out;
}

export function evaluateClipQuality(
  frames: CompactFrame[],
  kind: GestureKind,
  requireOrientation = true
): ClipQuality {
  const issues: string[] = [];
  if (frames.length < 15) {
    return {
      hz: 0,
      maxGapMs: 0,
      hasOrientation: false,
      ok: false,
      issues: ['Jumlah frame terlalu sedikit. Pastikan perangkat tersambung stabil.'],
    };
  }

  const sorted = [...frames].sort((a, b) => a.tMs - b.tMs);
  const durationMs = sorted[sorted.length - 1].tMs - sorted[0].tMs;
  const hz = durationMs > 0 ? ((sorted.length - 1) * 1000) / durationMs : 0;

  let maxGapMs = 0;
  for (let i = 1; i < sorted.length; i++) {
    const gap = sorted[i].tMs - sorted[i - 1].tMs;
    if (gap > maxGapMs) maxGapMs = gap;
  }

  const withQ = sorted.filter((f) => f.q !== null).length;
  const hasOrientation = withQ >= sorted.length * 0.9;

  if (hz < 20) {
    issues.push(`Laju data terlalu rendah (${hz.toFixed(1)} Hz). Minimal 20 Hz.`);
  }
  if (maxGapMs > 150) {
    issues.push(`Ada jeda data putus (${Math.round(maxGapMs)} ms). Ulangi rekaman.`);
  }
  if (requireOrientation && !hasOrientation) {
    issues.push('Data orientasi tiga dimensi tidak lengkap pada rekaman ini.');
  }

  // Motion sanity check for dynamic vs static
  let maxFingerSpan = 0;
  for (let j = 0; j < 5; j++) {
    let mn = Infinity;
    let mx = -Infinity;
    for (const f of sorted) {
      if (f.jari[j] < mn) mn = f.jari[j];
      if (f.jari[j] > mx) mx = f.jari[j];
    }
    if (mx - mn > maxFingerSpan) maxFingerSpan = mx - mn;
  }
  const peakGyro = sorted.reduce((m, f) => Math.max(m, f.g), 0);

  if (kind === 'dinamis' && peakGyro < 22 && maxFingerSpan < 14) {
    issues.push('Gerakan dinamis hampir tidak terdeteksi. Peragakan gerak lebih jelas.');
  }

  return {
    hz: Math.round(hz * 10) / 10,
    maxGapMs: Math.round(maxGapMs),
    hasOrientation,
    ok: issues.length === 0,
    issues,
  };
}
