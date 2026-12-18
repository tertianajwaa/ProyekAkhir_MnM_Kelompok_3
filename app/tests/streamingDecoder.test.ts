import assert from 'node:assert/strict';
import { AiStreamingDecoder } from '../src/engine/streamingDecoder';
import {
  createEmptyDataset,
  parseImportedDataset,
  validateModelMeta,
} from '../src/engine/trainingDb';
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
      { id: 'terima_kasih', nama: 'Terima Kasih', ucapan: 'Terima kasih', kind: 'dinamis' },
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

// 1. test_hysteresis_margin_and_repeat_unlock
{
  const meta = makeMeta();
  const decoder = new AiStreamingDecoder(meta);

  // Word 1 strong logits: softmax([0, 6, 0]) => [0.00247, 0.99507, 0.00247]
  const word1Logits = [0, 6, 0];
  const transLogits = [10, 0, 0];

  // Single-stride high logit must NOT emit
  const s1 = decoder.step(word1Logits);
  assert.equal(s1.emitted, null, 'Single-stride high logit must NOT emit');
  assert.equal(s1.topK[0].label.id, 'halo');
  assert(s1.topK[0].confidence >= 0.78, `Expected top1 >= 0.78, got ${s1.topK[0].confidence}`);

  // 2nd consecutive stride above threshold with margin >= 0.18 emits word 1
  const s2 = decoder.step(word1Logits);
  assert.notEqual(s2.emitted, null, '2nd consecutive stride must emit word 1');
  assert.equal(s2.emitted?.id, 'halo');

  // Holding word 1 must NOT re-emit while locked
  for (let i = 0; i < 4; i++) {
    const held = decoder.step(word1Logits);
    assert.equal(held.emitted, null, `Holding word 1 (iter ${i}) must NOT re-emit while locked`);
  }

  // 1 stride where P(__TRANSISI__) >= 0.55 unlocks word 1
  const unlockStep = decoder.step(transLogits);
  assert.equal(unlockStep.emitted, null, 'Transition stride must not emit');
  assert(
    unlockStep.transitionProb >= 0.55,
    `Expected transitionProb >= 0.55, got ${unlockStep.transitionProb}`
  );

  // After unlock, EMA ramps word 1 back up and emits on 2 consecutive strides >= threshold
  // Stride A after transition: pBar[1] ~= 0.55*0.995 + 0.45*0.448 ~= 0.749 (< 0.78, ramp-up)
  const r1 = decoder.step(word1Logits);
  assert.equal(r1.emitted, null, 'Ramp-up stride must not emit');
  // 1st stride >= 0.78 (streak = 1)
  const r2 = decoder.step(word1Logits);
  assert.equal(r2.emitted, null, '1st stride >= threshold after unlock must not emit');
  assert(r2.topK[0].confidence >= 0.78, `Expected >= 0.78 on r2, got ${r2.topK[0].confidence}`);
  // 2nd consecutive stride >= 0.78 (streak = 2 -> emits!)
  const r3 = decoder.step(word1Logits);
  assert.equal(r3.emitted?.id, 'halo', '2nd consecutive stride >= threshold after unlock must emit word 1 again');

  // Ambiguous pair (margin < 0.18) must NOT emit
  const freshDecoder = new AiStreamingDecoder(makeMeta());
  const ambiguousLogits = [-5, 4.0, 3.9]; // ~0.525 vs ~0.475 (margin ~0.05 < 0.18)
  for (let i = 0; i < 5; i++) {
    const res = freshDecoder.step(ambiguousLogits);
    assert.equal(res.emitted, null, 'Ambiguous pair must NOT emit');
  }

  // Explicit margin-gate verification: top1 >= threshold (0.50), yet top1 - top2 < 0.18
  const lowThreshDecoder = new AiStreamingDecoder(makeMeta({ threshold: 0.50, margin: 0.18 }));
  const closePairLogits = [-6, 4.0, 3.7]; // softmax => [~0, 0.574, 0.425], margin = 0.149 < 0.18
  for (let i = 0; i < 5; i++) {
    const res = lowThreshDecoder.step(closePairLogits);
    assert(res.topK[0].confidence >= 0.50, 'top1 should exceed 0.50 threshold');
    assert(
      res.topK[0].confidence - res.topK[1].confidence < 0.18,
      'margin should be below 0.18'
    );
    assert.equal(res.emitted, null, 'Pair with top1 >= threshold but margin < 0.18 must NOT emit');
  }

  // Temperature scaling check: high temperature flattens logits below threshold
  const hotDecoder = new AiStreamingDecoder(makeMeta({ temperature: 5.0 }));
  const hot1 = hotDecoder.step([0, 4, 0]);
  const hot2 = hotDecoder.step([0, 4, 0]);
  assert.equal(hot1.emitted, null);
  assert.equal(hot2.emitted, null, 'High temperature must scale down confidence below threshold');

  // reset() clears lock and EMA state
  decoder.reset();
  assert.equal(decoder.step(word1Logits).emitted, null);
  assert.equal(decoder.step(word1Logits).emitted?.id, 'halo');

  console.log('[PASS] 1. test_hysteresis_margin_and_repeat_unlock');
}

// 2. test_parse_imported_dataset_rejects_corrupt_and_wrong_schema
{
  // Corrupt JSON
  assert.throws(
    () => parseImportedDataset('{corrupt json!!!'),
    (err: unknown) => {
      assert(err instanceof Error, 'Must throw Error');
      assert(err.message.length > 5, 'Error message must be descriptive');
      return true;
    },
    'Corrupt JSON must throw descriptive Error'
  );

  // Wrong featureSchema
  const wrongSchema = {
    ...createEmptyDataset(),
    featureSchema: 'signa-legacy-v0',
  };
  assert.throws(
    () => parseImportedDataset(JSON.stringify(wrongSchema)),
    (err: unknown) => {
      assert(err instanceof Error, 'Must throw Error');
      assert(
        /skema|schema/i.test(err.message),
        `Expected descriptive Indonesian schema error, got: ${err.message}`
      );
      return true;
    },
    'Wrong featureSchema must throw descriptive Error'
  );

  // Valid dataset missing __TRANSISI__ should auto-ensure __TRANSISI__ at index 0
  const validWithoutTrans = {
    version: 1,
    featureSchema: FEATURE_SCHEMA_VERSION,
    labels: [{ id: 'halo', nama: 'Halo', ucapan: 'Halo', kind: 'dinamis' }],
    clips: [],
  };
  const parsed = parseImportedDataset(JSON.stringify(validWithoutTrans));
  assert.equal(parsed.labels[0].id, TRANSITION_LABEL_ID);
  assert.equal(parsed.labels[1].id, 'halo');

  console.log('[PASS] 2. test_parse_imported_dataset_rejects_corrupt_and_wrong_schema');
}

// 3. test_validate_model_meta_rejects_incompatible_schema
{
  // Wrong featureSchema
  const badSchemaMeta = { ...makeMeta(), featureSchema: 'wrong-schema-v99' };
  assert.throws(
    () => validateModelMeta(badSchemaMeta),
    (err: unknown) => {
      assert(err instanceof Error);
      assert(/skema|schema/i.test(err.message), `Unexpected message: ${err.message}`);
      return true;
    },
    'validateModelMeta must reject wrong featureSchema'
  );

  // Missing __TRANSISI__ at labels[0].id
  const missingTransMeta = {
    ...makeMeta(),
    labels: [
      { id: 'halo', nama: 'Halo', ucapan: 'Halo', kind: 'dinamis' },
      { id: 'terima_kasih', nama: 'Terima Kasih', ucapan: 'Terima kasih', kind: 'dinamis' },
    ],
  };
  assert.throws(
    () => validateModelMeta(missingTransMeta),
    (err: unknown) => {
      assert(err instanceof Error);
      assert(/__TRANSISI__|transisi/i.test(err.message), `Unexpected message: ${err.message}`);
      return true;
    },
    'validateModelMeta must reject missing __TRANSISI__ at labels[0].id'
  );

  // Valid meta passes
  const validated = validateModelMeta(makeMeta());
  assert.equal(validated.featureSchema, FEATURE_SCHEMA_VERSION);
  assert.equal(validated.labels[0].id, TRANSITION_LABEL_ID);

  // Duplicate label IDs must be rejected
  const dupLabelsMeta = {
    ...makeMeta(),
    labels: [
      { id: TRANSITION_LABEL_ID, nama: 'Transisi / Diam', ucapan: '', kind: 'transisi' as const },
      { id: 'halo', nama: 'Halo', ucapan: 'Halo', kind: 'dinamis' as const },
      { id: 'halo', nama: 'Halo Duplikat', ucapan: 'Halo', kind: 'dinamis' as const },
    ],
  };
  assert.throws(
    () => validateModelMeta(dupLabelsMeta),
    (err: unknown) => {
      assert(err instanceof Error);
      assert(/duplikat/i.test(err.message), `Expected duplicate error message, got: ${err.message}`);
      return true;
    },
    'validateModelMeta must reject duplicate label IDs'
  );

  console.log('[PASS] 3. test_validate_model_meta_rejects_incompatible_schema');
}

// 4. test_strict_consecutive_persistence_transition_guard_and_numerical_stability
{
  // (a) Non-consecutive pass-fail-pass (intervening sub-threshold / ambiguous stride) must NOT emit
  const d1 = new AiStreamingDecoder(makeMeta());
  const strongWord1 = [0, 6, 0];
  const midDip = [-10, 0, 0]; // softmax=[0, 0.5, 0.5] => EMA pBar[1] ~= 0.723 (in [0.663, 0.78))

  const p1 = d1.step(strongWord1);
  assert.equal(p1.emitted, null);
  assert(p1.topK[0].confidence >= 0.78);

  const dip = d1.step(midDip);
  assert.equal(dip.emitted, null);
  assert(dip.topK[0].confidence >= 0.78 * 0.85 && dip.topK[0].confidence < 0.78);

  const p2 = d1.step(strongWord1);
  assert.equal(
    p2.emitted,
    null,
    'Pass-fail-pass across an intervening sub-threshold stride must NOT emit'
  );
  assert(p2.topK[0].confidence >= 0.78);

  const p3 = d1.step(strongWord1);
  assert.equal(
    p3.emitted?.id,
    'halo',
    '2nd consecutive passing stride after reset must emit'
  );

  // (b) Intervening ambiguous stride (top1 >= threshold but margin < meta.margin) breaks streak
  const dAmbig = new AiStreamingDecoder(makeMeta({ threshold: 0.50, margin: 0.18, emaAlpha: 1.0 }));
  assert.equal(dAmbig.step([-6, 5, 0]).emitted, null); // pass 1
  assert.equal(dAmbig.step([-6, 4.0, 3.7]).emitted, null); // fail margin (~0.574 vs ~0.425)
  assert.equal(
    dAmbig.step([-6, 5, 0]).emitted,
    null,
    'Intervening ambiguous stride must reset streak so next single pass does NOT emit'
  );
  assert.equal(dAmbig.step([-6, 5, 0]).emitted?.id, 'halo');

  // (c) top1Prob <= transitionProb must NOT emit even if top1Prob >= threshold and transitionProb < unlock
  const dTrans = new AiStreamingDecoder(
    makeMeta({ threshold: 0.40, margin: 0.18, transitionUnlockProb: 0.55, emaAlpha: 1.0 })
  );
  // logits => softmax approx [0.50, 0.45, 0.05]
  const transDominant = [Math.log(0.5), Math.log(0.45), Math.log(0.05)];
  assert.equal(dTrans.step(transDominant).emitted, null);
  const t2 = dTrans.step(transDominant);
  assert(t2.topK[0].confidence >= 0.40 && t2.transitionProb < 0.55);
  assert.equal(t2.emitted, null, 'Must NOT emit when top1Prob <= transitionProb');

  // (d) Non-finite logits must return safe no-op without poisoning pBar
  const dNan = new AiStreamingDecoder(makeMeta());
  const firstBad = dNan.step([0, Number.NaN, 0]);
  assert.equal(firstBad.emitted, null);
  assert(Number.isFinite(firstBad.transitionProb));

  const ok1 = dNan.step(strongWord1);
  assert.equal(ok1.emitted, null);
  const midBad = dNan.step([0, Number.POSITIVE_INFINITY, 0]);
  assert.equal(midBad.emitted, null);
  assert(Number.isFinite(midBad.transitionProb));
  assert(Number.isFinite(midBad.topK[0].confidence));
  // Next valid stride still has finite probabilities and can finish emitting
  const ok2 = dNan.step(strongWord1);
  assert(Number.isFinite(ok2.topK[0].confidence));
  assert.equal(ok2.emitted?.id, 'halo');

  // (e) Large-logit softmax stability ([0, 1000, 0])
  const dLarge = new AiStreamingDecoder(makeMeta());
  const l1 = dLarge.step([0, 1000, 0]);
  assert.equal(l1.emitted, null);
  assert(Number.isFinite(l1.topK[0].confidence));
  assert(Math.abs(l1.topK[0].confidence - 1.0) < 1e-9);
  const l2 = dLarge.step([0, 1000, 0]);
  assert.equal(l2.emitted?.id, 'halo');

  console.log('[PASS] 4. test_strict_consecutive_persistence_transition_guard_and_numerical_stability');
}
