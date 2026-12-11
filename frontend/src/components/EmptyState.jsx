import React from 'react';
import { Link } from 'react-router-dom';

export function EmptyState({ icon: Icon, title, description, actionLabel, actionTo, onAction }) {
  return (
    <div className="card" style={{ padding: '44px 24px', textAlign: 'center' }}>
      <div style={{ maxWidth: 520, margin: '0 auto', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
        {Icon && (
          <div className="metric-icon-box" style={{ width: 52, height: 52, marginBottom: 14 }}>
            <Icon size={24} />
          </div>
        )}
        <h3 className="card-title" style={{ fontSize: '1.05rem' }}>{title}</h3>
        <p className="card-subtitle" style={{ marginTop: 8, fontSize: '0.85rem', lineHeight: 1.6 }}>
          {description}
        </p>
        {actionLabel && actionTo && (
          <Link to={actionTo} className="btn btn-primary" style={{ marginTop: 18 }}>
            {actionLabel}
          </Link>
        )}
        {actionLabel && !actionTo && onAction && (
          <button type="button" onClick={onAction} className="btn btn-primary" style={{ marginTop: 18 }}>
            {actionLabel}
          </button>
        )}
      </div>
    </div>
  );
}
