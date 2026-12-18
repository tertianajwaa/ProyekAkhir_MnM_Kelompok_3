import React, { useRef, useState } from 'react';
import { useSigna } from '../context/SignaContext';
import { FINGER_COLORS, FINGER_NAMES, RECORD_REPS } from '../types/signa';
import { toleranceLabel } from '../engine/recognition';

export const KamusPage: React.FC = () => {
  const {
    data,
    recognizedId,
    recordGesture,
    deleteGesture,
    loadSampleGestures,
    exportDictionary,
    importDictionaryFile,
    speakCustom,
    updateSettings,
    showToast,
  } = useSigna();

  const [nama, setNama] = useState('');
  const [ucapan, setUcapan] = useState('');
  const fileRef = useRef<HTMLInputElement | null>(null);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleanName = nama.trim();
    const cleanSpeech = ucapan.trim();
    if (!cleanName) {
      showToast('Isi nama gestur terlebih dahulu.', 'error');
      return;
    }
    const existing = data.kamus.find((g) => g.nama.toLowerCase() === cleanName.toLowerCase());
    if (
      existing &&
      !window.confirm(`Gestur "${existing.nama}" sudah ada. Rekam ulang dan ganti yang lama?`)
    ) {
      return;
    }
    recordGesture(cleanName, cleanSpeech, existing?.id);
    setNama('');
    setUcapan('');
  };

  return (
    <div className="page-kamus">
      <div className="page-head-row">
        <div>
          <h1 className="page-h1">Kamus gestur</h1>
          <p className="page-sub">
            Koleksi gestur pribadimu yang dikenali langsung dari lekuk lima jari dan arah gerak.
          </p>
        </div>
        <span className="quiet-count">{data.kamus.length} gestur tersimpan</span>
      </div>

      {/* Primary Spacious Gesture Library List directly on #FFFFFF */}
      <section className="kamus-collection" aria-label="Daftar gestur tersimpan">
        {data.kamus.length === 0 ? (
          <div className="kamus-empty-space">
            <p className="empty-lead">Belum ada gestur di kamus ini.</p>
            <p className="empty-sub">
              Rekam gestur baru di bawah dengan {RECORD_REPS} kali peragaan, atau muat lima contoh bawaan
              untuk langsung mencoba pengenalan.
            </p>
            <button type="button" className="pill-btn is-soft" onClick={loadSampleGestures}>
              Muat 5 gestur contoh
            </button>
          </div>
        ) : (
          <div className="gesture-list">
            {data.kamus.map((g) => {
              const matched = recognizedId === g.id;
              const summary = FINGER_NAMES.map(
                (n, i) => `${n} ${g.jari[i] < 35 ? 'lurus' : g.jari[i] < 70 ? 'setengah' : 'tekuk'}`
              ).join(', ');

              return (
                <article key={g.id} className={`g-entry${matched ? ' is-matched' : ''}`}>
                  <div className="g-silhouette" aria-hidden="true">
                    {g.jari.map((v, i) => (
                      <span
                        key={i}
                        style={{
                          height: `${Math.max(5, ((100 - v) / 100) * 32)}px`,
                          backgroundColor: FINGER_COLORS[i],
                        }}
                      />
                    ))}
                  </div>

                  <div className="g-main">
                    <div className="g-head">
                      <h3>{g.nama}</h3>
                      <span className="g-kind">{g.dinamis ? 'Gerakan dinamis' : 'Pose diam'}</span>
                      {g.contoh && <span className="g-kind is-muted">Contoh</span>}
                    </div>
                    <p className="g-phrase">“{g.ucapan || g.nama}”</p>
                    <p className="g-detail">{summary}</p>
                  </div>

                  <div className="g-actions">
                    <button
                      type="button"
                      className="text-action is-primary"
                      onClick={() => speakCustom(g.ucapan || g.nama)}
                    >
                      Dengarkan
                    </button>
                    <button
                      type="button"
                      className="text-action"
                      onClick={() => recordGesture(g.nama, g.ucapan, g.id)}
                    >
                      Rekam ulang
                    </button>
                    <button
                      type="button"
                      className="text-action is-danger"
                      onClick={() => deleteGesture(g.id)}
                    >
                      Hapus
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>

      {/* Unified Borderless Porcelain Island for Recording, Tolerance & Backup */}
      <section className="porcelain-island kamus-studio-island" aria-label="Perekaman dan pengaturan kamus">
        <form className="record-bar" onSubmit={handleSubmit} autoComplete="off">
          <div className="record-intro">
            <h2 className="island-title">Rekam gestur baru</h2>
            <p className="island-desc">
              Peragakan {RECORD_REPS} kali berturut-turut untuk pencocokan multi-sampel yang lebih akurat.
            </p>
          </div>
          <div className="record-inputs">
            <input
              type="text"
              maxLength={40}
              value={nama}
              onChange={(e) => setNama(e.target.value)}
              placeholder="Nama gestur (mis. Terima kasih)"
              aria-label="Nama gestur"
              required
            />
            <input
              type="text"
              maxLength={120}
              value={ucapan}
              onChange={(e) => setUcapan(e.target.value)}
              placeholder="Kalimat ucapan (opsional)"
              aria-label="Kalimat yang diucapkan"
            />
            <button type="submit" className="pill-btn is-dark">
              Rekam {RECORD_REPS}×
            </button>
          </div>
        </form>

        <div className="kamus-tools-row">
          <div className="tolerance-block">
            <div className="tol-head">
              <label htmlFor="in-skala">Kelonggaran pengenalan</label>
              <span className="mono">{toleranceLabel(data.set.skala)}</span>
            </div>
            <input
              id="in-skala"
              type="range"
              min={60}
              max={200}
              step={10}
              value={data.set.skala}
              onChange={(e) => updateSettings({ skala: Number(e.target.value) })}
            />
          </div>

          <div className="backup-block">
            <button type="button" className="soft-pill" onClick={exportDictionary}>
              Ekspor JSON
            </button>
            <button type="button" className="soft-pill" onClick={() => fileRef.current?.click()}>
              Impor JSON
            </button>
            <input
              ref={fileRef}
              type="file"
              accept=".json,application/json"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) importDictionaryFile(f);
                e.target.value = '';
              }}
            />
          </div>
        </div>
      </section>
    </div>
  );
};
