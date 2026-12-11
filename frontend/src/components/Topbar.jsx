import React from 'react';
import { Menu, RefreshCw } from 'lucide-react';

export default function Topbar({
  title,
  subtitle,
  onMenuClick,
  viewMode,
  onViewModeChange,
  onRefresh,
  loading,
}) {
  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          type="button"
          onClick={onMenuClick}
          className="btn-icon mobile-only"
          aria-label="Open navigation"
        >
          <Menu size={18} />
        </button>
        <div>
          <h1 className="topbar-title">{title}</h1>
          {subtitle && <p className="topbar-subtitle">{subtitle}</p>}
        </div>
      </div>

      <div className="topbar-actions">
        <div className="mode-toggle" role="group" aria-label="Telemetry data mode">
          <button
            type="button"
            onClick={() => onViewModeChange('real')}
            className={`mode-btn ${viewMode === 'real' ? 'active-real' : ''}`}
          >
            Real Artifacts
          </button>
          <button
            type="button"
            onClick={() => onViewModeChange('example')}
            className={`mode-btn ${viewMode === 'example' ? 'active-example' : ''}`}
          >
            Example Schema
          </button>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="btn-icon"
          title="Refresh telemetry"
          aria-label="Refresh telemetry"
        >
          <RefreshCw size={16} className={loading ? 'spin' : ''} style={loading ? { color: '#059669' } : {}} />
        </button>
      </div>
    </header>
  );
}
