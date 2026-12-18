import React from 'react';
import { useSigna } from '../context/SignaContext';
import { hasSpeechSynthesis } from '../engine/audio';
import { SpeechMode } from '../types/signa';
import { EngineMode, TRANSITION_LABEL_ID } from '../types/ai';

export const PengaturanPage: React.FC = () => {
  const { data, voices, aiModelMeta, updateSettings, speakCustom, resetAllData } = useSigna();
  const s = data.set;

  const speedLabel = s.kecepatan < 0.9 ? 'Pelan' : s.kecepatan > 1.1 ? 'Cepat' : 'Normal';
  const hasIdVoice = voices.some((v) => /^id/i.test(v.lang));
  const aiWordCount = aiModelMeta
    ? aiModelMeta.labels.filter((l) => l.id !== TRANSITION_LABEL_ID).length
    : 0;

  return (
    <div className="page-pengaturan">
      <div className="page-head-row">
        <div>
          <h1 className="page-h1">Pengaturan</h1>
          <p className="page-sub">
            Sesuaikan pembacaan suara, keterbacaan tampilan, dan orientasi ruang tiga dimensi.
          </p>
        </div>
      </div>

      <div className="settings-flow">
        <section className="setting-band" aria-labelledby="cat-suara">
          <div className="cat-col">
            <h2 id="cat-suara">Suara</h2>
            <p>Pembacaan otomatis setiap gestur dalam Bahasa Indonesia.</p>
          </div>
          <div className="ctrl-col">
            <label className="soft-toggle">
              <div>
                <strong>Bacakan kata otomatis</strong>
                <span>Ucapkan setiap gestur yang cocok melalui audio perangkat.</span>
              </div>
              <input
                type="checkbox"
                checked={s.suara}
                onChange={(e) => updateSettings({ suara: e.target.checked })}
              />
              <span className="tgl-track" />
            </label>

            <div className="soft-field">
              <label htmlFor="sel-mode-suara">Mode pembacaan kalimat</label>
              <select
                id="sel-mode-suara"
                value={s.modeSuara}
                onChange={(e) => updateSettings({ modeSuara: e.target.value as SpeechMode })}
              >
                <option value="antre">Antrean per kata (cepat, tidak saling potong)</option>
                <option value="klausa">Per klausa (gabung kata untuk kalimat panjang)</option>
                <option value="langsung">Langsung (potong ucapan sebelumnya)</option>
              </select>
              <p className="field-hint">
                {s.modeSuara === 'klausa'
                  ? 'Kata tetap muncul instan di layar, lalu dibacakan utuh per klausa saat ada jeda singkat.'
                  : s.modeSuara === 'antre'
                    ? 'Setiap kata yang dikenali masuk antrean suara sehingga gerakan cepat tetap terbaca lengkap.'
                    : 'Ucapan baru langsung menghentikan ucapan sebelumnya.'}
              </p>
            </div>

            {s.modeSuara === 'klausa' && (
              <div className="soft-field">
                <div className="slider-head">
                  <label htmlFor="in-jeda-klausa">Jeda sebelum ucapkan klausa</label>
                  <span className="mono">{(s.jedaKlausaMs / 1000).toFixed(2)} dtk</span>
                </div>
                <input
                  id="in-jeda-klausa"
                  type="range"
                  min={500}
                  max={2000}
                  step={100}
                  value={s.jedaKlausaMs}
                  onChange={(e) => updateSettings({ jedaKlausaMs: Number(e.target.value) })}
                />
              </div>
            )}

            <div className="soft-field">
              <label htmlFor="sel-suara">Jenis suara</label>
              <select
                id="sel-suara"
                value={s.namaSuara}
                onChange={(e) => updateSettings({ namaSuara: e.target.value })}
              >
                <option value="">Otomatis (Bahasa Indonesia)</option>
                {voices.map((v) => (
                  <option key={`${v.name}-${v.lang}`} value={v.name}>
                    {v.name} ({v.lang})
                  </option>
                ))}
              </select>
              <p className="field-hint">
                {!hasSpeechSynthesis
                  ? 'Peramban ini tidak mendukung suara otomatis.'
                  : hasIdVoice
                    ? 'Suara Bahasa Indonesia tersedia di perangkat ini.'
                    : 'Menggunakan suara bawaan sistem karena paket Bahasa Indonesia belum terpasang.'}
              </p>
            </div>

            <div className="soft-field">
              <div className="slider-head">
                <label htmlFor="in-speed">Kecepatan bicara</label>
                <span className="mono">
                  {speedLabel} ({s.kecepatan.toFixed(1)}×)
                </span>
              </div>
              <input
                id="in-speed"
                type="range"
                min={0.6}
                max={1.4}
                step={0.1}
                value={s.kecepatan}
                onChange={(e) => updateSettings({ kecepatan: Number(e.target.value) })}
              />
              <button
                type="button"
                className="text-action is-primary"
                onClick={() => speakCustom('Halo, ini suara Signa HandSense. Terima kasih.')}
              >
                Uji suara sekarang
              </button>
            </div>
          </div>
        </section>

        <section className="setting-band" aria-labelledby="cat-tampilan">
          <div className="cat-col">
            <h2 id="cat-tampilan">Tampilan</h2>
            <p>Kenyamanan baca untuk layar presentasi maupun penggunaan harian.</p>
          </div>
          <div className="ctrl-col">
            <label className="soft-toggle">
              <div>
                <strong>Ukuran teks lebih besar</strong>
                <span>Meningkatkan skala tipografi seluruh halaman secara proporsional.</span>
              </div>
              <input
                type="checkbox"
                checked={s.teksBesar}
                onChange={(e) => updateSettings({ teksBesar: e.target.checked })}
              />
              <span className="tgl-track" />
            </label>
          </div>
        </section>

        <section className="setting-band" aria-labelledby="cat-orientasi">
          <div className="cat-col">
            <h2 id="cat-orientasi">Orientasi 3D</h2>
            <p>Penyesuaian arah gerak bila sumbu tampilan perlu dibalik atau ditukar.</p>
          </div>
          <div className="ctrl-col">
            <label className="soft-toggle">
              <div>
                <strong>Balik arah miring kiri-kanan</strong>
                <span>Membalik orientasi sumbu roll secara horizontal.</span>
              </div>
              <input
                type="checkbox"
                checked={s.balikRoll}
                onChange={(e) => updateSettings({ balikRoll: e.target.checked })}
              />
              <span className="tgl-track" />
            </label>

            <label className="soft-toggle">
              <div>
                <strong>Balik arah miring depan-belakang</strong>
                <span>Membalik orientasi sumbu pitch secara vertikal.</span>
              </div>
              <input
                type="checkbox"
                checked={s.balikPitch}
                onChange={(e) => updateSettings({ balikPitch: e.target.checked })}
              />
              <span className="tgl-track" />
            </label>

            <label className="soft-toggle">
              <div>
                <strong>Tukar kedua sumbu arah</strong>
                <span>Menukar pembacaan miring samping dan depan-belakang.</span>
              </div>
              <input
                type="checkbox"
                checked={s.tukar}
                onChange={(e) => updateSettings({ tukar: e.target.checked })}
              />
              <span className="tgl-track" />
            </label>

            <label className="soft-toggle">
              <div>
                <strong>Mode respons cepat &amp; tolak transisi</strong>
                <span>
                  Mempercepat pengenalan (~0,3 detik/kata) dengan jendela stabilitas untuk kalimat panjang.
                </span>
              </div>
              <input
                type="checkbox"
                checked={s.modeCepat}
                onChange={(e) => updateSettings({ modeCepat: e.target.checked })}
              />
              <span className="tgl-track" />
            </label>

            <label className="soft-toggle">
              <div>
                <strong>Gunakan orientasi referensi model AI</strong>
                <span>
                  Menjaga kestabilan akurasi AI walaupun kalibrasi sumbu diulang di sesi berbeda.
                </span>
              </div>
              <input
                type="checkbox"
                checked={s.useModelReferenceQM}
                onChange={(e) => updateSettings({ useModelReferenceQM: e.target.checked })}
              />
              <span className="tgl-track" />
            </label>

            <label className="soft-toggle">
              <div>
                <strong>Sertakan orientasi saat mengenali kata</strong>
                <span>Membedakan gestur dengan bentuk jari sama namun arah tangan berbeda.</span>
              </div>
              <input
                type="checkbox"
                checked={s.pakaiMPU}
                onChange={(e) => updateSettings({ pakaiMPU: e.target.checked })}
              />
              <span className="tgl-track" />
            </label>

            <div className="soft-field">
              <label htmlFor="sel-mesin-pengenalan">Mesin pengenalan</label>
              <select
                id="sel-mesin-pengenalan"
                value={s.engineMode}
                onChange={(e) => updateSettings({ engineMode: e.target.value as EngineMode })}
              >
                <option value="otomatis">Otomatis (AI offline jika tersedia)</option>
                <option value="tahap1">Algoritma Tahap 1 (tanpa model AI)</option>
              </select>
              <p className="field-hint">
                {aiModelMeta
                  ? `Model AI aktif: ${aiWordCount} kata siap dipakai offline.`
                  : 'Belum ada model AI aktif — menggunakan algoritma Tahap 1.'}
              </p>
            </div>
          </div>
        </section>

        <section className="setting-band" aria-labelledby="cat-data">
          <div className="cat-col">
            <h2 id="cat-data">Data lokal</h2>
            <p>Seluruh profil dan kamus disimpan aman di peramban ini.</p>
          </div>
          <div className="ctrl-col">
            <div className="danger-block">
              <div>
                <strong>Hapus seluruh data tersimpan</strong>
                <p className="field-hint">
                  Menghapus profil kalibrasi, seluruh gestur kamus, dan pengaturan lokal.
                </p>
              </div>
              <button type="button" className="pill-btn is-danger" onClick={resetAllData}>
                Hapus semua data
              </button>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
