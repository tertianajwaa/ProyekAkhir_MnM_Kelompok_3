import { ActiveEngineStatus, EngineMode, SignaModelMeta } from '../types/ai';

export function resolveActiveEngine(
  engineMode: EngineMode,
  aiMeta: SignaModelMeta | null,
  mpuAvailable: boolean,
  hasQM: boolean,
  pakaiMPU: boolean
): ActiveEngineStatus {
  if (engineMode === 'tahap1' || aiMeta === null) {
    return 'tahap1';
  }
  if (aiMeta.usesOrientation && (!mpuAvailable || !hasQM || !pakaiMPU)) {
    return 'ai-fallback-orientasi';
  }
  return 'ai';
}
