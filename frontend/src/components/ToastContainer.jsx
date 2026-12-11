import React from 'react';
import { AlertCircle, CheckCircle2, X } from 'lucide-react';

export default function ToastContainer({ toasts, onDismiss }) {
  if (!toasts?.length) return null;

  return (
    <div className="toast-container" role="status" aria-live="polite">
      {toasts.map((t) => (
        <div
          key={t.id}
          className={`toast ${t.type === 'error' ? 'toast-error' : ''}`}
        >
          <div style={{ display: 'flex', alignItems: 'flex-start', gap: 8 }}>
            {t.type === 'error' ? (
              <AlertCircle size={16} color="#be123c" style={{ flexShrink: 0, marginTop: 2 }} />
            ) : (
              <CheckCircle2 size={16} color="#059669" style={{ flexShrink: 0, marginTop: 2 }} />
            )}
            <span>{t.message}</span>
          </div>
          <button
            type="button"
            className="btn-icon"
            onClick={() => onDismiss(t.id)}
            aria-label="Dismiss notification"
            style={{ padding: 4, border: 'none' }}
          >
            <X size={14} />
          </button>
        </div>
      ))}
    </div>
  );
}
