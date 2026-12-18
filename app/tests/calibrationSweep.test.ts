import assert from 'node:assert/strict';
import { computeSweepCalibrationBounds } from '../src/engine/recognition';
import { validateModelMeta } from '../src/engine/trainingDb';
import { FEATURE_SCHEMA_VERSION, TRANSITION_LABEL_ID } from '../src/types/ai';
import { RawFrame } from '../src/types/signa';

function makeSweepFrames(openVal: number, fistVal: number): RawFrame[] {
  const frames: RawFrame[] = [];
  for (let i = 0; i < 100; i++) {
    // First 12 frames open, then 3 open-close cycles
    const t = i < 12 ? 0 : (1 - Math.cos(((i - 12) / 88) * Math.PI * 6)) / 2;
    const v = Math.round(openVal + (fistVal - openVal) * t);
    // Inject a single wild outlier spike at i=50 to verify 5th/95th percentile rejects it
    const rawVal = i === 50 ? 4095 : i === 51 ? 0 : v;
    frames.push({
      raw: [rawVal, v, v, v, v],
      r: 2,
      p: -3,
      g: 10,
      mpu: true,
      q: [1, 0, 0, 0],
    });
  }
  return frames;
}

// 1. Standard polarity (buka < kepal) + outlier rejection
{
  const bounds = computeSweepCalibrationBounds(makeSweepFrames(1200, 3000));
  assert(Math.abs(bounds.buka[0] - 1200) < 60, `Expected buka ~1200, got ${bounds.buka[0]}`);
  assert(Math.abs(bounds.kepal[0] - 3000) < 60, `Expected kepal ~3000 (rejecting 4095 spike), got ${bounds.kepal[0]}`);
  console.log('[PASS] 1. test_sweep_standard_polarity_and_outlier_rejection');
}

// 2. Reversed polarity (buka > kepal)
{
  const bounds = computeSweepCalibrationBounds(makeSweepFrames(3100, 1100));
  assert(Math.abs(bounds.buka[1] - 3100) < 60, `Expected reversed buka ~3100, got ${bounds.buka[1]}`);
  assert(Math.abs(bounds.kepal[1] - 1100) < 60, `Expected reversed kepal ~1100, got ${bounds.kepal[1]}`);
  console.log('[PASS] 2. test_sweep_reversed_polarity');
}

// 3. validateModelMeta accepts & normalizes optional referenceQM and stays backwards-compatible when omitted
{
  const baseMeta = {
    version: 1,
    featureSchema: FEATURE_SCHEMA_VERSION,
    trainedAt: '2026-12-10T00:00:00Z',
    usesOrientation: true,
    labels: [
      { id: TRANSITION_LABEL_ID, nama: 'Transisi / Diam', ucapan: '', kind: 'transisi' },
      { id: 'halo', nama: 'Halo', ucapan: 'Halo', kind: 'statis' },
    ],
    temperature: 1.0,
    threshold: 0.78,
    emaAlpha: 0.55,
    margin: 0.18,
    persistStrides: 2,
    transitionUnlockProb: 0.55,
    evalReport: {
      splitMode: 'cross-session',
      verdict: 'SIAP_PAKAI',
      macroF1: 0.95,
      accuracy: 0.96,
      ece: 0.02,
      streamingTransitionFprPerMin: 0.0,
      perClass: [],
      confusionMatrix: [],
      topConfusions: [],
      warnings: [],
    },
  };

  const legacy = validateModelMeta(baseMeta);
  assert.equal(legacy.referenceQM, null, 'Legacy meta without referenceQM should default to null');

  const withQM = validateModelMeta({ ...baseMeta, referenceQM: [2, 0, 0, 0] });
  assert(withQM.referenceQM !== null);
  assert(Math.abs(withQM.referenceQM![0] - 1) < 1e-6, 'referenceQM should be unit normalized');
  console.log('[PASS] 3. test_validateModelMeta_referenceQM_optional_and_normalized');
}
