import React, { useState } from 'react';
import { useSigna } from '../context/SignaContext';
import { CalStepId, DIFF_FAIR, DIFF_GOOD, FINGER_NAMES } from '../types/signa';
import { HandViewport3D } from './HandViewport3D';

interface StepDef {
  id: CalStepId;
  num: string;
  title: string;
  desc: string;
  actionLabel: string;
  guideText: string;
}

const STEPS: StepDef[] = [
  {
    id: 'gyro',
    num: '1',
    title: 'Posisi awal',
    desc: 'Letakkan tangan mendatar dan diam sejenak untuk menyetel titik nol orientasi.',
    actionLabel: 'Mulai penyelarasan',
    guideText: 'Sumbu XYZ ditampilkan. Jaga tangan tetap tenang sampai selesai.',
  },
  {
    id: 'arah',
    num: '2',
    title: 'Orientasi tiga sumbu',
    desc: 'Ikuti tiga pose berurutan: tegak menyapa, miring ke kanan 45°, lalu tekuk ke depan 45°.',
    actionLabel: 'Kalibrasi orientasi',
    guideText: 'Memetakan sumbu ruang agar tangan digital mengikuti putaran 360°.',
  },
  {
    id: 'buka',
    num: '3',
    title: 'Tangan terbuka',
    desc: 'Luruskan kelima jari secara nyaman dan letakkan mendatar sebagai batas awal.',
    actionLabel: 'Rekam tangan terbuka',
    guideText: 'Pratinjau target posisi terbuka penuh dengan lima titik ujung jari aktif.',
  },
  {
    id: 'kepal',
    num: '4',
    title: 'Tangan mengepal',
    desc: 'Tekuk kelima jari hingga mengepal mantap lalu tahan selama dua detik.',
    actionLabel: 'Rekam tangan mengepal',
    guideText: 'Pratinjau target posisi mengepal penuh untuk menentukan rentang maksimum.',
  },
];

export const KalibrasiPage: React.FC = () => {
  const {
    source,
    data,
    aiModelMeta,
    calibrationDone,
    gyroCalDoneThisSession,
    activeCalStep,
    setActiveCalStep,
    runGyroCalibration,
    runAxisCalibration,
    runFingerCalibration,
    runSweepFingerCalibration,
    saveCalibrationProfile,
    applyCalibrationProfile,
    deleteCalibrationProfile,
    applyModelReferenceQM,
    updateSettings,
  } = useSigna();

  const [profileName, setProfileName] = useState('');
  const profiles = data.kalProfil || [];

  const isDone = (id: CalStepId) =>
    (id === 'gyro' && gyroCalDoneThisSession) ||
    (id === 'arah' && !!data.kal.qM) ||
    (id === 'buka' && Array.isArray(data.kal.buka)) ||
    (id === 'kepal' && Array.isArray(data.kal.kepal));

  const completedCount = STEPS.filter((s) => isDone(s.id)).length;
  const progressPct = Math.round((completedCount / 4) * 100);

  const runStep = (id: CalStepId) => {
    if (id === 'gyro') runGyroCalibration();
    else if (id === 'arah') runAxisCalibration();
    else if (id === 'buka') runFingerCalibration('buka');
    else runFingerCalibration('kepal');
  };

  const calPreviewPose: number[] | null =
    !source && activeCalStep === 'buka'
      ? [0, 0, 0, 0, 0]
      : !source && activeCalStep === 'kepal'
        ? [100, 100, 100, 100, 100]
        : null;

  const currentStep = STEPS.find((s) => s.id === activeCalStep) ?? STEPS[0];

  const hasLowSensitivity =
    calibrationDone &&
    data.kal.buka &&
    data.kal.kepal &&
    FINGER_NAMES.some((_, i) => Math.abs(data.kal.kepal![i] - data.kal.buka![i]) < DIFF_FAIR);

  return (
    <div className="page-kalibrasi">
      <div className="page-head-row">
        <div>
          <h1 className="page-h1">Kalibrasi perangkat</h1>
          <p className="page-sub">
            Selaraskan arah ruang dan rentang lima jari agar kembaran digital bergerak alami.
          </p>
        </div>
        <div className="cal-meter">
          <span className="cal-meter-text">
            {completedCount} dari 4 selesai
          </span>
          <div className="cal-meter-track">
            <div className="cal-meter-fill" style={{ width: `${progressPct}%` }} />
          </div>
        </div>
      </div>

      {hasLowSensitivity && (
        <div className="soft-alert" role="alert">
          Sensitivitas salah satu jari masih rendah. Ulangi kalibrasi dengan posisi buka dan kepal yang lebih mantap.
        </div>
      )}

      <div className="cal-split">
        <div className="cal-steps-col">
          {/* Fast Sweep Calibration + Orientation Lock Island */}
          <div className="porcelain-island cal-quick-island">
            <div className="cal-quick-head">
              <div>
                <h2 className="island-title">Kalibrasi konsisten untuk AI</h2>
                <p className="island-desc">
                  Sapuan buka–kepal otomatis membaca rentang alami kelima jari lebih stabil daripada
                  menahan satu pose diam, sementara orientasi 3 sumbu cukup dikunci sekali per perangkat.
                </p>
              </div>
              <div className="cal-quick-actions">
                <button
                  type="button"
                  className="pill-btn is-dark"
                  onClick={runSweepFingerCalibration}
                >
                  Sapuan buka–kepal (3,5 dtk)
                </button>
                {aiModelMeta?.referenceQM && (
                  <button
                    type="button"
                    className="soft-pill"
                    onClick={applyModelReferenceQM}
                  >
                    Selaraskan sumbu dengan model AI
                  </button>
                )}
              </div>
            </div>

            <div className="cal-lock-row">
              <label className="soft-toggle cal-lock-toggle">
                <div>
                  <strong>Kunci orientasi 3 sumbu</strong>
                  <span>
                    Mencegah kalibrasi ulang arah sumbu yang tidak sengaja menggeser hasil model AI.
                  </span>
                </div>
                <input
                  type="checkbox"
                  checked={data.set.lockOrientationQM}
                  onChange={(e) => updateSettings({ lockOrientationQM: e.target.checked })}
                />
                <span className="tgl-track" />
              </label>
            </div>
          </div>

          {STEPS.map((step) => {
            const done = isDone(step.id);
            const selected = activeCalStep === step.id;
            return (
              <div
                key={step.id}
                className={`cal-item${selected ? ' is-active' : ''}${done ? ' is-done' : ''}`}
                onClick={() => setActiveCalStep(step.id)}
              >
                <span className="cal-num mono">{step.num}</span>
                <div className="cal-content">
                  <div className="cal-title-row">
                    <h3>{step.title}</h3>
                    <span className={`cal-pill-state${done ? ' is-done' : selected ? ' is-now' : ''}`}>
                      {done ? 'Selesai' : selected ? 'Aktif' : 'Menunggu'}
                    </span>
                  </div>
                  <p className="cal-desc">{step.desc}</p>
                  {selected && (
                    <div className="cal-action-wrap">
                      <button
                        type="button"
                        className="pill-btn is-dark"
                        onClick={(e) => {
                          e.stopPropagation();
                          runStep(step.id);
                        }}
                      >
                        {done ? 'Ulangi langkah ini' : step.actionLabel}
                      </button>
                    </div>
                  )}
                </div>
              </div>
            );
          })}

          {calibrationDone && data.kal.buka && data.kal.kepal && (
            <div className="cal-quality-strip">
              <h2 className="quiet-heading">Profil rentang jari</h2>
              <div className="quality-pills">
                {FINGER_NAMES.map((name, i) => {
                  const diff = Math.abs(data.kal.kepal![i] - data.kal.buka![i]);
                  const label =
                    diff >= DIFF_GOOD ? 'Optimal' : diff >= DIFF_FAIR ? 'Cukup' : 'Rendah';
                  const cls =
                    diff >= DIFF_GOOD ? 'is-good' : diff >= DIFF_FAIR ? 'is-fair' : 'is-low';
                  return (
                    <div key={name} className="quality-chip">
                      <span>{name}</span>
                      <strong className={cls}>{label}</strong>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Saved Per-User Calibration Profiles */}
          <div className="porcelain-island cal-profiles-island" aria-label="Profil kalibrasi pemakai">
            <h2 className="island-title">Profil kalibrasi pemakai</h2>
            <p className="island-desc">
              Simpan profil kalibrasi per orang agar tidak perlu kalibrasi ulang saat berganti pemakai.
            </p>
            <form
              className="cal-profile-form"
              onSubmit={(e) => {
                e.preventDefault();
                if (!profileName.trim()) return;
                saveCalibrationProfile(profileName);
                setProfileName('');
              }}
            >
              <input
                type="text"
                maxLength={32}
                value={profileName}
                onChange={(e) => setProfileName(e.target.value)}
                placeholder="Nama pemakai (mis. Andi)"
                aria-label="Nama profil kalibrasi"
              />
              <button type="submit" className="pill-btn is-soft" disabled={!calibrationDone}>
                Simpan profil ini
              </button>
            </form>

            {profiles.length > 0 && (
              <div className="cal-profile-list">
                {profiles.map((p) => {
                  const active = data.kalProfilAktif === p.id;
                  return (
                    <div key={p.id} className={`cal-profile-chip${active ? ' is-active' : ''}`}>
                      <button
                        type="button"
                        className="cal-profile-pick"
                        onClick={() => applyCalibrationProfile(p.id)}
                      >
                        {p.nama}
                        {active ? ' · Aktif' : ''}
                      </button>
                      <button
                        type="button"
                        className="cal-profile-del"
                        aria-label={`Hapus profil ${p.nama}`}
                        onClick={() => deleteCalibrationProfile(p.id)}
                      >
                        ×
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        <aside className="cal-stage-col" aria-label="Pratinjau 3D kalibrasi">
          <div className="porcelain-island cal-stage-island">
            <div className="cal-stage-top">
              <span className="cal-stage-step">Langkah {currentStep.num}</span>
              <span className="cal-stage-name">{currentStep.title}</span>
            </div>
            <HandViewport3D
              className="cal-3d-canvas"
              cameraZ={14.8}
              targetY={-0.18}
              calStepOverride={activeCalStep}
              previewPoseOverride={calPreviewPose}
            />
            <p className="cal-stage-note">{currentStep.guideText}</p>
          </div>
        </aside>
      </div>
    </div>
  );
};
