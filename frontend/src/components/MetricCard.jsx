import React from 'react';

export default function MetricCard({
  title,
  value,
  subtitle,
  delta,
  deltaSuffix = '',
  icon: Icon,
  available = true,
}) {
  return (
    <div className="card card-interactive">
      <div className="metric-card-top">
        <div>
          <p className="metric-label">{title}</p>
          <p className={`metric-value ${available ? '' : 'muted'}`}>
            {available ? value : 'Not Yet Trained'}
          </p>
        </div>
        {Icon && (
          <div className="metric-icon-box">
            <Icon size={20} />
          </div>
        )}
      </div>
      <div className="metric-footer">
        <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {subtitle}
        </span>
        {available && delta !== undefined && delta !== null && (
          <span className={`badge ${delta >= 0 ? 'badge-emerald' : 'badge-rose'}`}>
            {delta >= 0 ? `+${delta}${deltaSuffix}` : `${delta}${deltaSuffix}`}
          </span>
        )}
      </div>
    </div>
  );
}
