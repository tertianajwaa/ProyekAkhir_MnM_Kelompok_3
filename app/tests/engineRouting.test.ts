import assert from 'node:assert/strict';
import { resolveActiveEngine } from '../src/engine/engineRouting';
import {
  FEATURE_SCHEMA_VERSION,
  SignaModelMeta,
  TRANSITION_LABEL_ID,
} from '../src/types/ai';

function makeMeta(overrides: Partial<SignaModelMeta> = {}): SignaModelMeta {
  return {
    version: 1,
    featureSchema: FEATURE_SCHEMA_VERSION,
    trainedAt: '2026-12-09T00:00:00Z',
    usesOrientation: true,
    labels: [
      { id: TRANSITION_LABEL_ID, nama: 'Transisi / Diam', ucapan: '', kind: 'transisi' },
      { id: 'halo', nama: 'Halo', ucapan: 'Halo', kind: 'dinamis' },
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
      macroF1: 0.94,
      accuracy: 0.95,
      ece: 0.03,
      streamingTransitionFprPerMin: 0.2,
      perClass: [],
      confusionMatrix: [],
      topConfusions: [],
      warnings: [],
    },
    ...overrides,
  };
}

// 1. Returns 'ai' when engineMode === 'otomatis', aiMeta loaded (usesOrientation: true), mpuAvailable && hasQM && pakaiMPU
{
  const meta = makeMeta({ usesOrientation: true });
  // Note: resolveActiveEngine does not depend on Stage 1 kamus length — works even when Stage 1 kamus is empty
  const status = resolveActiveEngine('otomatis', meta, true, true, true);
  assert.equal(status, 'ai', 'Must return ai when otomatik + model ready + orientation complete');
  console.log('[PASS] 1. test_returns_ai_when_auto_and_orientation_ready');
}

// 2. Returns 'ai-fallback-orientasi' when usesOrientation: true and ANY of !mpuAvailable, !hasQM, or !pakaiMPU
{
  const meta = makeMeta({ usesOrientation: true });
  assert.equal(
    resolveActiveEngine('otomatis', meta, false, true, true),
    'ai-fallback-orientasi',
    'Missing MPU must trigger ai-fallback-orientasi'
  );
  assert.equal(
    resolveActiveEngine('otomatis', meta, true, false, true),
    'ai-fallback-orientasi',
    'Missing qM calibration must trigger ai-fallback-orientasi'
  );
  assert.equal(
    resolveActiveEngine('otomatis', meta, true, true, false),
    'ai-fallback-orientasi',
    'Disabled pakaiMPU setting must trigger ai-fallback-orientasi'
  );
  assert.equal(
    resolveActiveEngine('otomatis', meta, false, false, false),
    'ai-fallback-orientasi',
    'All orientation preconditions missing must trigger ai-fallback-orientasi'
  );
  console.log('[PASS] 2. test_returns_fallback_when_orientation_required_but_unavailable');
}

// 3. Returns 'ai' when aiMeta has usesOrientation: false even if !mpuAvailable, !hasQM, or !pakaiMPU
{
  const meta = makeMeta({ usesOrientation: false });
  assert.equal(
    resolveActiveEngine('otomatis', meta, false, false, false),
    'ai',
    'Model without orientation dependency must stay on ai even without MPU/qM/pakaiMPU'
  );
  assert.equal(
    resolveActiveEngine('otomatis', meta, false, true, true),
    'ai',
    'Model without orientation dependency must stay on ai when !mpuAvailable'
  );
  assert.equal(
    resolveActiveEngine('otomatis', meta, true, false, true),
    'ai',
    'Model without orientation dependency must stay on ai when !hasQM'
  );
  console.log('[PASS] 3. test_returns_ai_when_model_does_not_require_orientation');
}

// 4. Returns 'tahap1' when engineMode === 'tahap1' or aiMeta === null
{
  const meta = makeMeta({ usesOrientation: true });
  const metaNoOri = makeMeta({ usesOrientation: false });
  assert.equal(
    resolveActiveEngine('tahap1', meta, true, true, true),
    'tahap1',
    'Explicit tahap1 mode must force tahap1 even with valid model'
  );
  assert.equal(
    resolveActiveEngine('tahap1', meta, false, false, false),
    'tahap1',
    'Explicit tahap1 mode must return tahap1 rather than orientation fallback'
  );
  assert.equal(
    resolveActiveEngine('tahap1', metaNoOri, true, true, true),
    'tahap1',
    'Explicit tahap1 mode must force tahap1 for non-orientation model too'
  );
  assert.equal(
    resolveActiveEngine('otomatis', null, true, true, true),
    'tahap1',
    'Missing aiMeta must fall back to tahap1'
  );
  assert.equal(
    resolveActiveEngine('otomatis', null, false, false, false),
    'tahap1',
    'Missing aiMeta without orientation must return tahap1'
  );
  console.log('[PASS] 4. test_returns_tahap1_when_forced_or_no_model');
}
