import React from 'react';
import { useSigna } from '../context/SignaContext';
import { TabId } from '../types/signa';

const NAV_ITEMS: Array<{ id: TabId; label: string }> = [
  { id: 'live', label: 'Live' },
  { id: 'kalibrasi', label: 'Kalibrasi' },
  { id: 'kamus', label: 'Kamus' },
  { id: 'latih', label: 'Latih AI' },
  { id: 'pengaturan', label: 'Pengaturan' },
];

export const TopNav: React.FC = () => {
  const { activeTab, setActiveTab, source, connectSerial, disconnect } = useSigna();

  const handleKeyDown = (e: React.KeyboardEvent, idx: number) => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    e.preventDefault();
    const nextIdx = (idx + (e.key === 'ArrowRight' ? 1 : NAV_ITEMS.length - 1)) % NAV_ITEMS.length;
    setActiveTab(NAV_ITEMS[nextIdx].id);
  };

  return (
    <header className="top-nav">
      <div className="top-nav-inner">
        <button
          type="button"
          className="brand-mark"
          onClick={() => setActiveTab('live')}
          aria-label="Signa HandSense"
        >
          <svg className="brand-bars" viewBox="0 0 24 18" fill="none" aria-hidden="true">
            <line x1="2.5" y1="6" x2="2.5" y2="12" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
            <line x1="7.2" y1="3.5" x2="7.2" y2="14.5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
            <line x1="12" y1="1.5" x2="12" y2="16.5" stroke="#0A74C2" strokeWidth="1.6" strokeLinecap="round" />
            <line x1="16.8" y1="4" x2="16.8" y2="14" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
            <line x1="21.5" y1="6.5" x2="21.5" y2="11.5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          </svg>
          <span className="brand-word">signa</span>
        </button>

        <nav className="nav-links" role="tablist" aria-label="Navigasi utama">
          {NAV_ITEMS.map((item, idx) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={active}
                tabIndex={active ? 0 : -1}
                className={`nav-item${active ? ' is-active' : ''}`}
                onClick={() => setActiveTab(item.id)}
                onKeyDown={(e) => handleKeyDown(e, idx)}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="nav-actions">
          {source ? (
            <button type="button" className="pill-btn is-soft" onClick={() => disconnect()}>
              <i className={`status-dot dot-${source}`} />
              <span>{source === 'serial' ? 'Tersambung' : 'Simulasi'}</span>
            </button>
          ) : (
            <button type="button" className="pill-btn is-dark" onClick={connectSerial}>
              <i className="status-dot dot-idle" />
              <span>Hubungkan</span>
            </button>
          )}
        </div>
      </div>
    </header>
  );
};
