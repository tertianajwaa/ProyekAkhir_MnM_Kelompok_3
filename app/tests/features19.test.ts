import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  evaluateClipQuality,
  extractWindow19x50,
  resampleClipTo50Hz,
  toCompactFrame,
} from '../src/engine/features19';
import { CompactFrame, FEATURE_CHANNELS, WINDOW_FRAMES } from '../src/types/ai';

function eulerToQuat(rollDeg: number, pitchDeg: number, yawDeg: number): [number, number, number, number] {
  const cr = Math.cos((rollDeg * Math.PI) / 360);
  const sr = Math.sin((rollDeg * Math.PI) / 360);
  const cp = Math.cos((pitchDeg * Math.PI) / 360);
  const sp = Math.sin((pitchDeg * Math.PI) / 360);
  const cy = Math.cos((yawDeg * Math.PI) / 360);
  const sy = Math.sin((yawDeg * Math.PI) / 360);
  // ZYX intrinsic (yaw -> pitch -> roll)
  const w = cy * cp * cr + sy * sp * sr;
  const x = cy * cp * sr - sy * sp * cr;
  const y = cy * sp * cr + sy * cp * sr;
  const z = sy * cp * cr - cy * sp * sr;
  const n = Math.hypot(w, x, y, z) || 1;
  return [w / n, x / n, y / n, z / n];
}

// 1. Bounds & gravity yaw-invariance
{
  const qYaw0 = eulerToQuat(15, -20, 0);
  const qYaw90 = eulerToQuat(15, -20, 90);
  const makeClip = (q: [number, number, number, number]): CompactFrame[] =>
    Array.from({ length: 50 }, (_, i) => ({
      tMs: i * 20,
      jari: [10, 40, 60, 80, 100],
      q,
      a: [0.1, -0.2, 0.05],
      g: 2,
    }));

  const f0 = extractWindow19x50(makeClip(qYaw0), null, 0);
  const f90 = extractWindow19x50(makeClip(qYaw90), null, 0);
  assert.equal(f0.length, FEATURE_CHANNELS * WINDOW_FRAMES);

  for (let ch = 10; ch <= 12; ch++) {
    for (let t = 0; t < WINDOW_FRAMES; t++) {
      const diff = Math.abs(f0[ch * WINDOW_FRAMES + t] - f90[ch * WINDOW_FRAMES + t]);
      assert(diff < 1e-4, `Gravity channel ${ch} must be yaw-invariant, diff=${diff}`);
    }
  }
  for (let ch = 0; ch < FEATURE_CHANNELS; ch++) {
    for (let t = 0; t < WINDOW_FRAMES; t++) {
      const v = f0[ch * WINDOW_FRAMES + t];
      assert(Number.isFinite(v), `Non-finite feature at ch=${ch}, t=${t}`);
      if (ch < 5) assert(v >= 0 && v <= 1, `Finger channel out of [0,1]: ${v}`);
      else assert(v >= -1 && v <= 1, `Channel ${ch} out of [-1,1]: ${v}`);
    }
  }
  console.log('[PASS] 1. test_19ch_bounds_and_gravity_yaw_invariance');
}

// 2. Antipodal quaternion sign flip (-q) produces zero angular velocity spike
{
  const qBase = eulerToQuat(10, 5, 30);
  const frames: CompactFrame[] = Array.from({ length: 50 }, (_, i) => ({
    tMs: i * 20,
    jari: [20, 20, 20, 20, 20],
    q: i >= 10 ? [-qBase[0], -qBase[1], -qBase[2], -qBase[3]] : qBase,
    a: [0, 0, 0],
    g: 0,
  }));
  const feat = extractWindow19x50(frames, null, 0);
  for (let ch = 13; ch <= 15; ch++) {
    const v = Math.abs(feat[ch * WINDOW_FRAMES + 10]);
    assert(v < 1e-3, `Antipodal flip must not spike ch ${ch}, got ${v}`);
  }
  console.log('[PASS] 2. test_antipodal_quaternion_sign_flip');
}

// 3. 25 Hz jittery timestamps resample cleanly to 50 Hz uniform grid
{
  const frames25Hz: CompactFrame[] = Array.from({ length: 26 }, (_, i) => {
    const jitter = i === 0 || i === 25 ? 0 : (i % 2 === 0 ? 5 : -4);
    const tMs = i * 40 + jitter;
    const p = (i / 25) * 100;
    const q = eulerToQuat(i * 1.5, 0, 0);
    return {
      tMs,
      jari: [p, 100 - p, 50, 25, 75],
      q: i >= 12 ? [-q[0], -q[1], -q[2], -q[3]] : q,
      a: [0.1, 0, 0],
      g: 30,
    };
  });
  const resampled = resampleClipTo50Hz(frames25Hz);
  assert(resampled.length >= 50, `Expected >=50 resampled frames, got ${resampled.length}`);
  for (let i = 0; i < resampled.length; i++) {
    assert.equal(resampled[i].tMs, i * 20);
    const q = resampled[i].q!;
    const norm = Math.hypot(q[0], q[1], q[2], q[3]);
    assert(Math.abs(norm - 1) < 1e-4, `Quaternion norm must be 1, got ${norm}`);
  }
  const win = extractWindow19x50(resampled, null, 0);
  for (let i = 0; i < win.length; i++) assert(Number.isFinite(win[i]), 'Resampled features must be finite');
  console.log('[PASS] 3. test_25hz_jitter_resampling_to_50hz');
}

// 4. Clip quality guard
{
  const lowHz: CompactFrame[] = Array.from({ length: 10 }, (_, i) => ({
    tMs: i * 100, // 10 Hz
    jari: [0, 0, 0, 0, 0],
    q: [1, 0, 0, 0],
    a: [0, 0, 0],
    g: 0,
  }));
  const qLow = evaluateClipQuality(lowHz, 'statis', true);
  assert.equal(qLow.ok, false, '10 Hz clip must be rejected');

  const gapped: CompactFrame[] = Array.from({ length: 40 }, (_, i) => ({
    tMs: i < 20 ? i * 20 : i * 20 + 220, // 240 ms gap
    jari: [0, 0, 0, 0, 0],
    q: [1, 0, 0, 0],
    a: [0, 0, 0],
    g: 0,
  }));
  const qGap = evaluateClipQuality(gapped, 'statis', true);
  assert.equal(qGap.ok, false, 'Clip with >150 ms gap must be rejected');

  const flatDynamic: CompactFrame[] = Array.from({ length: 60 }, (_, i) => ({
    tMs: i * 20,
    jari: [50, 50, 50, 50, 50],
    q: [1, 0, 0, 0],
    a: [0, 0, 0],
    g: 1,
  }));
  const qFlat = evaluateClipQuality(flatDynamic, 'dinamis', true);
  assert.equal(qFlat.ok, false, 'Motionless dynamic clip must be flagged');

  const compact = toCompactFrame(
    { raw: [1000, 1000, 1000, 1000, 1000], r: 0, p: 0, g: 5, mpu: true, q: [1, 0, 0, 0], a: [0.1, 0, 0] },
    [10, 20, 30, 40, 50],
    120
  );
  assert.equal(compact.tMs, 120);
  assert.deepEqual(compact.jari, [10, 20, 30, 40, 50]);
  console.log('[PASS] 4. test_clip_quality_guard');
}

// 5. Golden fixture determinism
{
  const goldenPath = path.resolve(process.cwd(), '../shared/golden_frames_v1.json');
  const golden = JSON.parse(fs.readFileSync(goldenPath, 'utf-8'));
  const resampled = resampleClipTo50Hz(golden.frames);
  const feat = extractWindow19x50(resampled, golden.qM, 5);
  assert.equal(feat.length, golden.expected_ch_first.length);
  let maxDiff = 0;
  for (let i = 0; i < feat.length; i++) {
    const d = Math.abs(feat[i] - golden.expected_ch_first[i]);
    if (d > maxDiff) maxDiff = d;
  }
  assert(maxDiff < 1e-5, `Golden fixture mismatch, maxDiff=${maxDiff}`);
  console.log(`[PASS] 5. test_golden_fixture_determinism (maxDiff=${maxDiff.toExponential(2)})`);
}
