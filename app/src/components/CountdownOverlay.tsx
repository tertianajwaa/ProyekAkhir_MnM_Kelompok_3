import React from 'react';
import { useSigna } from '../context/SignaContext';

export const CountdownOverlay: React.FC = () => {
  const { overlay, cancelOverlay, closeOverlay } = useSigna();
  if (!overlay.open) return null;

  const isActionWord = typeof overlay.angka === 'string' && overlay.angka.length > 2;

  return (
    <div className="overlay-backdrop" role="dialog" aria-modal="true" aria-labelledby="ov-title">
      <div className="overlay-sheet">
        <p className="ov-step">{overlay.langkah}</p>
        <h2 id="ov-title" className="ov-title">
          {overlay.judul}
        </h2>
        {overlay.angka !== '' && (
          <div className={`ov-num${isActionWord ? ' is-word' : ''}`} aria-live="assertive">
            {overlay.angka}
          </div>
        )}
        {overlay.progres && (
          <div className="ov-track">
            <div className="ov-fill" style={{ width: `${overlay.progresPct}%` }} />
          </div>
        )}
        {overlay.info && <p className="ov-info">{overlay.info}</p>}
        <div className="ov-actions">
          {overlay.batal && (
            <button type="button" className="pill-btn is-soft" onClick={cancelOverlay}>
              Batal
            </button>
          )}
          {overlay.ok && (
            <button type="button" className="pill-btn is-dark" onClick={closeOverlay} autoFocus>
              Selesai
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
