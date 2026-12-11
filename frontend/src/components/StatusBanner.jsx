import React from 'react';
import { AlertTriangle, CheckCircle2, Cpu, Eye, Info, Upload } from 'lucide-react';

export default function StatusBanner({
  viewMode,
  onViewModeChange,
  trainingCompleted,
  manifest,
  onOpenUploader,
}) {
  if (viewMode === 'example') {
    return (
      <div className="banner banner-amber">
        <div style={{ display: 'flex', alignItems: 'flex-start', gap: 12, maxWidth: 820 }}>
          <AlertTriangle size={20} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
              <span className="badge badge-amber">Illustrative Example Only</span>
              <strong style={{ fontSize: '0.86rem' }}>Schema Preview Mode (Not Real Training Data)</strong>
            </div>
            <p style={{ margin: '6px 0 0', fontSize: '0.78rem' }}>
              These charts and comparison cards illustrate the JSON structure produced by{' '}
              <code className="inline-code">training/notebooks/ReasonLab_Qwen25_3B_GRPO.ipynb</code>. Switch
              back to <strong>Real Artifacts</strong> to view actual Colab outputs.
            </p>
          </div>
        </div>
        <button type="button" onClick={() => onViewModeChange('real')} className="btn btn-secondary">
          Return to Real Artifacts
        </button>
      </div>
    );
  }

  if (!trainingCompleted) {
    return (
      <div className="banner banner-mint">
        <div style={{ display: 'flex', alignItems: 'flex-start', gap: 12, maxWidth: 760 }}>
          <div className="metric-icon-box" style={{ background: '#ffffff' }}>
            <Info size={18} />
          </div>
          <div>
            <h2 style={{ margin: 0, fontSize: '0.9rem', fontWeight: 650, color: '#064e3b' }}>
              Colab GRPO Training Not Yet Completed / Artifacts Not Loaded
            </h2>
            <p style={{ margin: '5px 0 0', fontSize: '0.8rem', color: '#475569' }}>
              No real training logs or evaluation results were found in <code className="inline-code">artifacts/</code>.
              Run <code className="inline-code">training/notebooks/ReasonLab_Qwen25_3B_GRPO.ipynb</code> on Google Colab
              Tesla T4 and import <code className="inline-code">reasonlab_artifacts.zip</code>. The{' '}
              <strong>Reward Verifier</strong> and <strong>Dataset Explorer</strong> are live right now.
            </p>
          </div>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
          <button type="button" onClick={onOpenUploader} className="btn btn-primary">
            <Upload size={14} />
            Import Colab Artifacts
          </button>
          <button type="button" onClick={() => onViewModeChange('example')} className="btn btn-secondary">
            <Eye size={14} />
            Preview Example Schema
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="banner">
      <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        <div className="metric-icon-box">
          <CheckCircle2 size={18} />
        </div>
        <div>
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
            <span className="badge badge-emerald">Verified Real Colab Telemetry</span>
            {manifest?.run_id && (
              <span className="mono" style={{ fontSize: '0.76rem', color: '#64748b' }}>
                {manifest.run_id}
              </span>
            )}
          </div>
          <p style={{ margin: '4px 0 0', fontSize: '0.78rem', color: '#475569' }}>
            Model: <strong>{manifest?.base_model || 'unsloth/Qwen2.5-3B-Instruct'}</strong> →{' '}
            <strong>{manifest?.model_name || 'Qwen2.5-3B-GRPO'}</strong> · Dataset:{' '}
            <strong>{manifest?.dataset_name || 'openai/gsm8k'}</strong>
          </p>
        </div>
      </div>

      {manifest?.gpu_name && (
        <div className="pale-box" style={{ display: 'inline-flex', alignItems: 'center', gap: 8, padding: '8px 12px', fontSize: '0.78rem' }}>
          <Cpu size={15} color="#059669" />
          <strong>{manifest.gpu_name}</strong>
          {manifest.gpu_vram_gb ? <span style={{ color: '#64748b' }}>({manifest.gpu_vram_gb} GB)</span> : null}
        </div>
      )}
    </div>
  );
}
