import React, { useState } from 'react';
import { Database, Eye, History } from 'lucide-react';
import { Card } from '../components/Card';
import { EmptyState } from '../components/EmptyState';

export default function TrainingHistoryPage({ dataState }) {
  const { trainingLogs, trainingHistory, evaluation } = dataState;
  const dbSessions = trainingHistory?.training_sessions || [];
  const dbEvals = trainingHistory?.evaluation_records || [];
  const [selectedSession, setSelectedSession] = useState(null);

  if (!trainingLogs && !dbSessions.length && !dbEvals.length) {
    return (
      <EmptyState
        icon={History}
        title="No GRPO Training Runs Recorded Yet"
        description="Once you execute training/notebooks/ReasonLab_Qwen25_3B_GRPO.ipynb on Google Colab and import training_logs.json, your SQLite experiment history table and inspectable run details will appear here."
        actionLabel="Open Training Studio"
        actionTo="/training-studio"
      />
    );
  }

  const manifest = trainingLogs?.manifest;
  const steps = trainingLogs?.steps || [];
  const summary = trainingLogs?.summary;
  const report = evaluation?.report;

  // Merge DB sessions with active preview/manifest if in example mode
  const tableRows =
    dbSessions.length > 0
      ? dbSessions.map((sess) => {
          const matchingEval = dbEvals.find((ev) => ev.run_id === sess.run_id) || dbEvals[0];
          return {
            run_id: sess.run_id,
            created_at: sess.created_at,
            model_name: `${sess.base_model} → ${sess.model_name}`,
            total_steps: sess.total_steps,
            peak_reward: sess.peak_reward,
            accuracy: matchingEval ? `${(matchingEval.grpo_accuracy * 100).toFixed(1)}%` : '—',
            status: 'Completed',
            raw: sess,
          };
        })
      : manifest
        ? [
            {
              run_id: manifest.run_id,
              created_at: manifest.created_at,
              model_name: `${manifest.base_model} → ${manifest.model_name}`,
              total_steps: summary?.total_steps ?? manifest.total_steps,
              peak_reward: summary?.peak_reward_mean,
              accuracy: report ? `${(report.grpo_accuracy * 100).toFixed(1)}%` : '—',
              status: trainingLogs.data_source === 'illustrative_example' ? 'Example Preview' : 'Completed',
              raw: manifest,
            },
          ]
        : [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
      <Card
        title="Experiment History Table"
        subtitle="Persisted Colab training sessions and evaluation outcomes (click Inspect for details)"
        action={<Database size={18} color="#059669" />}
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Date (UTC)</th>
                <th>Run ID</th>
                <th>Model Identifiers</th>
                <th>Steps</th>
                <th>Best Reward</th>
                <th>Eval Accuracy</th>
                <th>Status</th>
                <th>Details</th>
              </tr>
            </thead>
            <tbody>
              {tableRows.map((row) => (
                <tr key={row.run_id}>
                  <td className="mono" style={{ fontSize: '0.74rem' }}>
                    {String(row.created_at).slice(0, 19).replace('T', ' ')}
                  </td>
                  <td className="mono" style={{ fontWeight: 600 }}>{row.run_id}</td>
                  <td style={{ fontSize: '0.76rem' }}>{row.model_name}</td>
                  <td className="mono">{row.total_steps}</td>
                  <td className="mono" style={{ fontWeight: 700, color: '#059669' }}>
                    {row.peak_reward !== null && row.peak_reward !== undefined
                      ? Number(row.peak_reward).toFixed(3)
                      : '—'}
                  </td>
                  <td className="mono">{row.accuracy}</td>
                  <td>
                    <span className={`badge ${row.status === 'Example Preview' ? 'badge-amber' : 'badge-emerald'}`}>
                      {row.status}
                    </span>
                  </td>
                  <td>
                    <button
                      type="button"
                      className="btn btn-secondary"
                      style={{ padding: '5px 10px', fontSize: '0.74rem' }}
                      onClick={() => setSelectedSession(row)}
                    >
                      <Eye size={13} />
                      Inspect
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {selectedSession && (
        <Card
          title={`Experiment Details: ${selectedSession.run_id}`}
          subtitle="Full stored metadata and configuration snapshot"
          action={
            <button type="button" className="btn btn-secondary" onClick={() => setSelectedSession(null)}>
              Close
            </button>
          }
        >
          <pre className="code-block mono">{JSON.stringify(selectedSession.raw, null, 2)}</pre>
        </Card>
      )}

      {steps.length > 0 && (
        <Card title="Step-by-Step GRPO Telemetry" subtitle="Logged global steps from trainer.state.log_history">
          <div className="table-wrap">
            <table className="data-table mono">
              <thead>
                <tr>
                  <th>Step</th>
                  <th>Loss</th>
                  <th>Mean Reward</th>
                  <th>Reward Std</th>
                  <th>KL</th>
                  <th>GPU Mem (MB)</th>
                  <th>Correctness</th>
                </tr>
              </thead>
              <tbody>
                {steps.map((s) => (
                  <tr key={s.step}>
                    <td><strong>{s.step}</strong></td>
                    <td>{s.loss !== null ? s.loss.toFixed(4) : '—'}</td>
                    <td style={{ color: '#059669', fontWeight: 700 }}>
                      {s.reward_mean !== null ? s.reward_mean.toFixed(3) : '—'}
                    </td>
                    <td>{s.reward_std !== null ? s.reward_std.toFixed(3) : '—'}</td>
                    <td>{s.kl !== null ? s.kl.toFixed(4) : '—'}</td>
                    <td>
                      {s.gpu_memory_allocated_mb !== null && s.gpu_memory_allocated_mb !== undefined
                        ? s.gpu_memory_allocated_mb.toFixed(0)
                        : '—'}
                    </td>
                    <td>
                      {s.reward_components?.correctness_reward_func !== undefined
                        ? s.reward_components.correctness_reward_func.toFixed(3)
                        : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}
