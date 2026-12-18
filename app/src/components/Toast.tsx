import React from 'react';
import { useSigna } from '../context/SignaContext';

export const Toast: React.FC = () => {
  const { toast } = useSigna();
  if (!toast.open) return null;

  return (
    <div className={`toast-bar toast-${toast.jenis}`} role="status" aria-live="polite">
      {toast.teks}
    </div>
  );
};
