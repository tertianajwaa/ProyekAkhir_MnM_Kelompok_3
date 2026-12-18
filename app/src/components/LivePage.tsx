import React from 'react';
import { useSigna } from '../context/SignaContext';
import { DEMO_PRESETS, FINGER_COLORS, FINGER_NAMES, View3DMode } from '../types/signa';
import { HandViewport3D } from './HandViewport3D';

const MODE_LABELS: Array<{ id: View3DMode; label: string }> = [
  { id: 'dual', label: 'Dual' },
  { id: 'physical', label: 'Glove' },
  { id: 'twin', label: 'Twin' },
];

export const LivePage: React.FC = () => {
  const {
    source,
    webSerialSupported,
    calibrationDone,
    liveFrame,
    liveFeatures,
    mpuAvailable,
    liveHz,
    isTransitioning,
    activeEngineStatus,
    recognizedWord,
    matchHint,
    sentence,
    view3DMode,
    setView3DMode,
    showAxes,
    setShowAxes,
    alignDirection,
    triggerResetCamera,
    demo,
    activePresetId,
    updateDemo,
    startDemo,
    disconnect,
    speakSentence,
    removeLastWord,
    clearSentence,
  } = useSigna();

  const scrollToWorkspace = () => {
    document.getElementById('live-workspace')?.scrollIntoView({ behavior: 'smooth' });
  };

  const rollDisplay =
    liveFrame && mpuAvailable
      ? `${(liveFeatures ? liveFeatures.roll : liveFrame.r).toFixed(1)}°`
      : '—';
  const pitchDisplay =
    liveFrame && mpuAvailable
      ? `${(liveFeatures ? liveFeatures.pitch : liveFrame.p).toFixed(1)}°`
      : '—';
  const motionState =
    liveFrame && mpuAvailable
      ? liveFrame.g < 40
        ? 'Diam'
        : `${liveFrame.g.toFixed(0)}°/dtk`
      : '—';

  return (
    <div className="page-live">
      {/* FULL-VIEWPORT SCULPTURAL WHITE DIGITAL TWIN HERO */}
      <section className="white-hero" aria-label="Ruang Digital Twin Signa HandSense">
        {/* Whisper-soft studio light bloom & oversized architectural watermark behind 3D */}
        <div className="hero-aura" aria-hidden="true" />
        <div className="hero-watermark" aria-hidden="true">
          Signa
        </div>

        {/* Unframed full-bleed 3D sculpture */}
        <HandViewport3D className="hero-canvas" cameraZ={16.2} targetY={-0.1} />

        {/* Live spatial whisper pill strictly inside 3D workspace when active */}
        {source && (
          <div className="spatial-readout" aria-live="polite">
            <i className="readout-dot" />
            <span>{recognizedWord || (source === 'demo' ? 'Mode simulasi aktif' : 'Pelacakan aktif')}</span>
            <span className="mono readout-num">{rollDisplay}</span>
          </div>
        )}

        <div className="hero-grid">
          {/* Left editorial sculpture title */}
          <div className="hero-left">
            <h1 className="hero-headline">
              <span className="hl-light">Signa</span>
              <span className="hl-strong">HandSense</span>
            </h1>
            <p className="hero-lead">
              Gerak alami tanganmu, hidup sebagai kembaran digital secara seketika.
            </p>
          </div>

          {/* Right concise action */}
          <div className="hero-right">
            <p className="hero-blurb">
              Satu sarung tangan untuk membaca lekuk lima jari dan orientasi ruang tiga dimensi
              dengan sinkronisasi langsung di layar.
            </p>
            <div className="hero-cta-row">
              {source === 'demo' ? (
                <button type="button" className="pill-btn is-soft" onClick={() => disconnect()}>
                  Hentikan simulasi
                </button>
              ) : (
                <button type="button" className="pill-btn is-dark" onClick={startDemo}>
                  Coba simulasi
                </button>
              )}
              <button type="button" className="text-action" onClick={scrollToWorkspace}>
                Lihat telemetri
              </button>
            </div>
            {!webSerialSupported && (
              <p className="quiet-warn">
                Sambungan USB langsung memerlukan Chrome atau Edge. Simulasi tetap berjalan penuh.
              </p>
            )}
          </div>

          {/* Bottom-left quiet caption */}
          <div className="hero-foot-left">
            <span className="quiet-meta">
              {isTransitioning ? 'Transisi tangan…' : 'Pelacakan 5 jari & orientasi 360°'}
            </span>
            <span className="quiet-meta mono">{liveHz > 0 ? `${liveHz} Hz` : '50 Hz'}</span>
            <span className="quiet-meta">
              {activeEngineStatus === 'ai' ? 'AI Offline' : 'Tahap 1'}
            </span>
          </div>

          {/* Bottom-center minimal floating 3D sculpture controls */}
          <div className="hero-foot-center" role="group" aria-label="Kontrol tampilan 3D">
            <div className="seg-group">
              {MODE_LABELS.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  aria-pressed={view3DMode === m.id}
                  className={`seg-btn${view3DMode === m.id ? ' is-active' : ''}`}
                  onClick={() => setView3DMode(m.id)}
                >
                  {m.label}
                </button>
              ))}
            </div>
            <button
              type="button"
              className={`ghost-btn${showAxes ? ' is-on' : ''}`}
              onClick={() => setShowAxes(!showAxes)}
            >
              Sumbu
            </button>
            <button type="button" className="ghost-btn" onClick={alignDirection}>
              Luruskan
            </button>
            <button type="button" className="ghost-btn" onClick={triggerResetCamera}>
              Reset
            </button>
          </div>
        </div>
      </section>

      {/* GENEROUS WHITESPACE — LIVE TRANSLATION & TELEMETRY (ZERO HORIZONTAL LINES) */}
      <section id="live-workspace" className="live-space">
        {/* Simulation Porcelain Island (appears smoothly when Simulation is active) */}
        {source === 'demo' && (
          <div className="porcelain-island sim-island" aria-label="Kendali simulasi tanpa alat">
            <div className="sim-top">
              <div>
                <h2 className="island-title">Simulasi tanpa alat</h2>
                <p className="island-desc">Pilih pose cepat atau geser lekukan jari dan arah tangan.</p>
              </div>
              <div className="preset-pills" role="group" aria-label="Preset gestur cepat">
                {DEMO_PRESETS.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    className={`soft-pill${activePresetId === p.id ? ' is-active' : ''}`}
                    onClick={() =>
                      updateDemo(
                        {
                          jari: [...p.jari] as [number, number, number, number, number],
                          roll: p.roll,
                          pitch: p.pitch,
                          lambai: p.lambai,
                        },
                        p.id
                      )
                    }
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="sim-sliders-grid">
              {FINGER_NAMES.map((name, i) => (
                <div key={name} className="clean-slider">
                  <label htmlFor={`sim-f-${i}`}>
                    <span>{name}</span>
                    <span className="mono">{demo.jari[i]}%</span>
                  </label>
                  <input
                    id={`sim-f-${i}`}
                    type="range"
                    min={0}
                    max={100}
                    value={demo.jari[i]}
                    onChange={(e) => {
                      const next = [...demo.jari] as [number, number, number, number, number];
                      next[i] = Number(e.target.value);
                      updateDemo({ jari: next }, null);
                    }}
                  />
                </div>
              ))}
              <div className="clean-slider">
                <label htmlFor="sim-roll">
                  <span>Miring kiri-kanan</span>
                  <span className="mono">{demo.roll}°</span>
                </label>
                <input
                  id="sim-roll"
                  type="range"
                  min={-90}
                  max={90}
                  value={demo.roll}
                  onChange={(e) => updateDemo({ roll: Number(e.target.value) }, null)}
                />
              </div>
              <div className="clean-slider">
                <label htmlFor="sim-pitch">
                  <span>Miring depan-belakang</span>
                  <span className="mono">{demo.pitch}°</span>
                </label>
                <input
                  id="sim-pitch"
                  type="range"
                  min={-80}
                  max={80}
                  value={demo.pitch}
                  onChange={(e) => updateDemo({ pitch: Number(e.target.value) }, null)}
                />
              </div>
              <div className="clean-slider">
                <label htmlFor="sim-wave">
                  <span>Melambai</span>
                  <span className="mono">{demo.lambai}°</span>
                </label>
                <input
                  id="sim-wave"
                  type="range"
                  min={-80}
                  max={80}
                  value={demo.lambai}
                  onChange={(e) => updateDemo({ lambai: Number(e.target.value) }, null)}
                />
              </div>
            </div>
          </div>
        )}

        {/* Open Borderless Two-Column Live Workspace directly on #FFFFFF */}
        <div className="open-live-grid">
          <div className="open-translation">
            <h2 className="quiet-heading">Terjemahan langsung</h2>
            <p className={`giant-word${recognizedWord ? '' : ' is-idle'}`} aria-live="assertive">
              {recognizedWord || 'Menunggu gestur'}
            </p>
            <p className="word-caption">
              {!source
                ? 'Aktifkan simulasi atau sambungkan perangkat untuk mulai membaca isyarat.'
                : !calibrationDone
                  ? 'Selesaikan kalibrasi rentang jari terlebih dahulu.'
                  : activeEngineStatus === 'ai-fallback-orientasi' &&
                      matchHint !== 'Gestur cocok.' &&
                      matchHint !== 'Gestur dinamis cocok.'
                    ? 'Orientasi 3D belum siap — sementara beralih ke mode standar.'
                    : matchHint}
            </p>

            <div className="token-flow" aria-label="Susunan kalimat">
              {sentence.length === 0 ? (
                <span className="token-empty">Kata yang dikenali akan tersusun di sini.</span>
              ) : (
                sentence.map((word, idx) => (
                  <span key={`${word}-${idx}`} className="word-pill">
                    {word}
                  </span>
                ))
              )}
            </div>

            <div className="quiet-actions">
              <button type="button" className="text-action is-primary" onClick={speakSentence}>
                Ucapkan kalimat
              </button>
              <button type="button" className="text-action" onClick={removeLastWord}>
                Hapus kata terakhir
              </button>
              <button type="button" className="text-action is-muted" onClick={clearSentence}>
                Bersihkan
              </button>
            </div>
          </div>

          <div className="open-telemetry">
            <div className="tel-head">
              <h2 className="quiet-heading">Respons lima jari</h2>
              <span className={`tel-status${source ? ' is-live' : ''}`}>
                {source ? 'Aktif' : 'Siaga'}
              </span>
            </div>

            <div className="sculptural-bars">
              {FINGER_NAMES.map((name, i) => {
                const pct = liveFeatures
                  ? Math.round(liveFeatures.jari[i])
                  : liveFrame
                    ? Math.round(Math.min(100, Math.max(0, (liveFrame.raw[i] * 100) / 4095)))
                    : null;

                return (
                  <div key={name} className="s-bar-row">
                    <span className="s-bar-name">{name}</span>
                    <div
                      className="s-bar-track"
                      role="meter"
                      aria-label={`Kelenturan ${name}`}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={pct ?? 0}
                    >
                      <div
                        className="s-bar-fill"
                        style={{
                          width: `${pct ?? 0}%`,
                          backgroundColor: FINGER_COLORS[i],
                        }}
                      />
                    </div>
                    <span className="s-bar-val mono">{pct !== null ? `${pct}%` : '—'}</span>
                  </div>
                );
              })}
            </div>

            <div className="orient-inline" aria-label="Orientasi tiga dimensi">
              <div>
                <span>Roll</span>
                <strong className="mono">{rollDisplay}</strong>
              </div>
              <div>
                <span>Pitch</span>
                <strong className="mono">{pitchDisplay}</strong>
              </div>
              <div>
                <span>Gerak</span>
                <strong className="mono">{motionState}</strong>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
