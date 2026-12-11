import React from 'react';

export function DashboardSkeleton() {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div className="grid-4">
        {[1, 2, 3, 4].map((i) => (
          <div key={i} className="card">
            <div className="skeleton" style={{ height: 14, width: '55%', marginBottom: 14 }} />
            <div className="skeleton" style={{ height: 28, width: '45%', marginBottom: 16 }} />
            <div className="skeleton" style={{ height: 12, width: '75%' }} />
          </div>
        ))}
      </div>
      <div className="grid-2">
        {[1, 2].map((i) => (
          <div key={i} className="card">
            <div className="skeleton" style={{ height: 16, width: '50%', marginBottom: 16 }} />
            <div className="skeleton" style={{ height: 230, width: '100%' }} />
          </div>
        ))}
      </div>
    </div>
  );
}
