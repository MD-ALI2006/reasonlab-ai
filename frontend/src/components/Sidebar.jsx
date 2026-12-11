import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  Activity,
  Award,
  Cpu,
  Database,
  FlaskConical,
  GitCompareArrows,
  History,
  Info,
  LayoutDashboard,
  X,
} from 'lucide-react';

export const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/training-studio', label: 'Training Studio', icon: Cpu },
  { to: '/playground', label: 'Reasoning Playground', icon: FlaskConical },
  { to: '/comparisons', label: 'Model Comparison', icon: GitCompareArrows },
  { to: '/reward-analytics', label: 'Reward Analytics', icon: Award },
  { to: '/datasets', label: 'Dataset Explorer', icon: Database },
  { to: '/history', label: 'Training History', icon: History },
  { to: '/about', label: 'About Project', icon: Info },
];

export default function Sidebar({ open, onClose, trainingCompleted }) {
  return (
    <>
      {open && <div className="sidebar-backdrop mobile-only" onClick={onClose} />}

      <aside className={`sidebar ${open ? 'open' : ''}`} aria-label="Main navigation">
        <div className="sidebar-header">
          <div className="brand-group">
            <div className="brand-icon">
              <Activity size={20} />
            </div>
            <div>
              <p className="brand-title">ReasonLab AI</p>
              <p className="brand-sub">GRPO · Qwen2.5-3B</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="btn-icon mobile-only"
            aria-label="Close navigation"
          >
            <X size={16} />
          </button>
        </div>

        <nav className="sidebar-nav">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === '/'}
                onClick={onClose}
                className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
              >
                <Icon size={16} />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div className="sidebar-status-box">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '0.74rem' }}>
              <span style={{ color: '#64748b', fontWeight: 600 }}>Colab Artifacts</span>
              <span className={`badge ${trainingCompleted ? 'badge-emerald' : 'badge-neutral'}`}>
                {trainingCompleted ? 'Ready' : 'Pending'}
              </span>
            </div>
            <p style={{ margin: '6px 0 0', fontSize: '0.72rem', color: '#64748b' }}>
              SkillCraft AI Internship · Task 05
            </p>
          </div>
        </div>
      </aside>
    </>
  );
}
