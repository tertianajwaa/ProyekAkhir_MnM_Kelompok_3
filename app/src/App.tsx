import React from 'react';
import { SignaProvider, useSigna } from './context/SignaContext';
import { TopNav } from './components/TopNav';
import { LivePage } from './components/LivePage';
import { KalibrasiPage } from './components/KalibrasiPage';
import { KamusPage } from './components/KamusPage';
import { TrainingPage } from './components/TrainingPage';
import { PengaturanPage } from './components/PengaturanPage';
import { CountdownOverlay } from './components/CountdownOverlay';
import { Toast } from './components/Toast';

const AppContent: React.FC = () => {
  const { activeTab } = useSigna();

  return (
    <div className="app-shell">
      <TopNav />
      <main className="app-main" key={activeTab}>
        {activeTab === 'live' && <LivePage />}
        {activeTab === 'kalibrasi' && <KalibrasiPage />}
        {activeTab === 'kamus' && <KamusPage />}
        {activeTab === 'latih' && <TrainingPage />}
        {activeTab === 'pengaturan' && <PengaturanPage />}
      </main>
      <footer className="app-footer">
        <span className="footer-brand">Signa HandSense</span>
        <span className="footer-note">Control the world with your hand</span>
      </footer>
      <CountdownOverlay />
      <Toast />
    </div>
  );
};

export const App: React.FC = () => (
  <SignaProvider>
    <AppContent />
  </SignaProvider>
);

export default App;
