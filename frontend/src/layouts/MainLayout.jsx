import React, { useState } from 'react';
import { Outlet, useLocation, useNavigate } from 'react-router-dom';
import { RefreshCw } from 'lucide-react';
import Sidebar from '../components/Sidebar';
import Topbar from '../components/Topbar';
import StatusBanner from '../components/StatusBanner';
import ToastContainer from '../components/ToastContainer';
import { DashboardSkeleton } from '../components/Skeleton';

const PAGE_META = {
  '/': {
    title: 'Dashboard',
    subtitle: 'Overview of GRPO training progress, GSM8K accuracy, and experiment telemetry',
  },
  '/training-studio': {
    title: 'Training Studio',
    subtitle: 'Free Tesla T4 (Kaggle / Colab) setup, Unsloth Qwen2.5-3B config, and artifact import',
  },
  '/playground': {
    title: 'Reasoning Playground',
    subtitle: 'Interactive mathematical solver, challenge presets, and deterministic reward verifier',
  },
  '/comparisons': {
    title: 'Model Comparison',
    subtitle: 'Side-by-side Base vs GRPO evaluation metrics and reasoning traces on GSM8K',
  },
  '/reward-analytics': {
    title: 'Reward Analytics',
    subtitle: 'Interactive Recharts curves for total reward, components, loss, and GPU memory',
  },
  '/datasets': {
    title: 'Dataset Explorer',
    subtitle: 'GSM8K mathematical reasoning benchmark problems, schema, and #### answers',
  },
  '/history': {
    title: 'Training History',
    subtitle: 'SQLite experiment history table, run details inspector, and step-level logs',
  },
  '/about': {
    title: 'About Project',
    subtitle: 'GRPO methodology, Unsloth efficiency, GSM8K benchmark, and SkillCraft Task 05',
  },
};

export default function MainLayout({ dataState, toastState }) {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const location = useLocation();
  const navigate = useNavigate();

  const meta = PAGE_META[location.pathname] || PAGE_META['/'];
  const trainingCompleted = Boolean(dataState.systemStatus?.artifacts?.training_completed);

  return (
    <div className="app-shell">
      <Sidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        trainingCompleted={trainingCompleted}
      />

      <div className="main-column">
        <Topbar
          title={meta.title}
          subtitle={meta.subtitle}
          onMenuClick={() => setSidebarOpen(true)}
          viewMode={dataState.viewMode}
          onViewModeChange={dataState.setViewMode}
          onRefresh={dataState.refresh}
          loading={dataState.loading}
        />

        <main className="main-content">
          {dataState.error && (
            <div className="banner banner-rose">
              <span style={{ fontSize: '0.84rem' }}>
                <strong>Backend Error:</strong> {dataState.error}
              </span>
              <button type="button" onClick={dataState.refresh} className="btn btn-secondary">
                <RefreshCw size={14} />
                Retry
              </button>
            </div>
          )}

          <StatusBanner
            viewMode={dataState.viewMode}
            onViewModeChange={dataState.setViewMode}
            trainingCompleted={trainingCompleted}
            manifest={dataState.trainingLogs?.manifest || dataState.systemStatus?.artifacts?.manifest}
            onOpenUploader={() => navigate('/training-studio')}
          />

          {dataState.loading ? <DashboardSkeleton /> : <Outlet />}
        </main>

        <footer className="app-footer">
          <div className="footer-inner">
            <span>
              <strong>ReasonLab AI</strong> · Reasoning Reinforcement Learning with GRPO (Unsloth + Qwen2.5-3B + GSM8K)
            </span>
            <span>SkillCraft Technology AI Engineering Internship · Task 05</span>
          </div>
        </footer>
      </div>

      <ToastContainer toasts={toastState.toasts} onDismiss={toastState.dismissToast} />
    </div>
  );
}
