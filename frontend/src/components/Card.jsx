import React from 'react';

export function Card({ title, subtitle, action, children, interactive = false, style = {} }) {
  return (
    <section className={`card ${interactive ? 'card-interactive' : ''}`} style={style}>
      {(title || subtitle || action) && (
        <div className="card-header">
          <div>
            {title && <h3 className="card-title">{title}</h3>}
            {subtitle && <p className="card-subtitle">{subtitle}</p>}
          </div>
          {action && <div>{action}</div>}
        </div>
      )}
      {children}
    </section>
  );
}
