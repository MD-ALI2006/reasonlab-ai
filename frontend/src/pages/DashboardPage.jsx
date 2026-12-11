import React from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  Award,
  CheckSquare,
  Cpu,
  Database,
  FileCode2,
  FlaskConical,
  GitCompareArrows,
  TrendingUp,
} from 'lucide-react';
import MetricCard from '../components/MetricCard';
import RewardCharts from '../components/RewardCharts';
import ArtifactUploader from '../components/ArtifactUploader';
import { Card } from '../components/Card';

export default function DashboardPage({ dataState, notify }) {
  const {
    viewMode,
    systemStatus,
    dashboardSummary,
    trainingLogs,
    trainingHistory,
    evaluation,
    refresh,
  } = dataState;

  const report = evaluation?.report || null;
  const summary = dashboardSummary;
  const hasDisplayData = viewMode === 'example' || Boolean(trainingLogs) || Boolean(report);

  const accuracyPct = report
    ? `${(report.grpo_accuracy * 100).toFixed(1)}%`
    : summary?.evaluation_accuracy
      ? `${(summary.evaluation_accuracy.grpo * 100).toFixed(1)}%`
      : null;
  const accuracyDelta = report ? Number(report.accuracy_improvement_pp.toFixed(1)) : null;

  const latestReward =
    summary?.latest_reward !== null && summary?.latest_reward !== undefined
      ? `${Number(summary.latest_reward).toFixed(2)} / 4.5`
      : null;
  const bestReward =
    summary?.best_reward !== null && summary?.best_reward !== undefined
      ? Number(summary.best_reward).toFixed(2)
      : null;

  const totalSteps = summary?.training_steps ?? trainingLogs?.summary?.total_steps ?? null;
  const datasetTrainCount = summary?.dataset_statistics?.final_train_count;
  const datasetEvalCount = summary?.dataset_statistics?.final_eval_count;
  const datasetLabel =
    datasetTrainCount !== undefined && datasetTrainCount !== null
      ? `${datasetTrainCount} train / ${datasetEvalCount ?? '—'} eval`
      : 'Pending Colab run (GSM8K corpus: 7,473/1,319)';

  const recentSessions = trainingHistory?.training_sessions?.slice(0, 5) || [];
  const importEvents = trainingHistory?.import_events?.slice(0, 4) || [];

  const quickLinks = [
    { to: '/training-studio', title: 'Training Studio', desc: 'Colab Tesla T4 guide & import', icon: Cpu },
    { to: '/playground', title: 'Reasoning Playground', desc: 'Math challenges & reward lab', icon: FlaskConical },
    { to: '/comparisons', title: 'Model Comparison', desc: 'Base vs GRPO GSM8K traces', icon: GitCompareArrows },
    { to: '/datasets', title: 'Dataset Explorer', desc: 'GSM8K prompts & #### parser', icon: Database },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
      {/* Welcome & Model Identity */}
      <Card>
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 16 }}>
          <div style={{ maxWidth: 680 }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8, marginBottom: 8 }}>
              <span className="badge badge-emerald">ReasonLab AI Research Dashboard</span>
              <span className="badge badge-neutral">SkillCraft Task 05</span>
            </div>
            <h2 style={{ margin: 0, fontSize: '1.25rem', color: '#064e3b' }}>
              Mathematical Reasoning with Group Relative Policy Optimization (GRPO)
            </h2>
            <p style={{ margin: '6px 0 0', fontSize: '0.84rem', color: '#475569' }}>
              Fine-tuning <code className="inline-code">unsloth/Qwen2.5-3B-Instruct</code> on{' '}
              <code className="inline-code">openai/gsm8k</code> using deterministic rule-based rewards on a free
              Kaggle Tesla T4 GPU (Colab-compatible notebook included).
            </p>
          </div>
          <div className="pale-box" style={{ minWidth: 260, fontSize: '0.78rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
              <span style={{ color: '#64748b' }}>Training Status</span>
              <span className={`badge ${summary?.training_status === 'completed' ? 'badge-emerald' : 'badge-neutral'}`}>
                {summary?.training_status === 'completed'
                  ? 'Completed'
                  : summary?.training_status === 'partial'
                    ? 'Partial'
                    : 'Not Started'}
              </span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
              <span style={{ color: '#64748b' }}>Current Model</span>
              <strong className="mono" style={{ fontSize: '0.72rem' }}>
                {summary?.current_model || 'Qwen2.5-3B-Instruct'}
              </strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: '#64748b' }}>Dataset Size</span>
              <span className="mono" style={{ fontSize: '0.72rem' }}>{datasetLabel}</span>
            </div>
          </div>
        </div>
      </Card>

      {/* KPI Metrics */}
      <div className="grid-4">
        <MetricCard
          title="Evaluation Accuracy"
          value={accuracyPct}
          available={Boolean(accuracyPct) && hasDisplayData}
          delta={accuracyDelta}
          deltaSuffix=" pp"
          subtitle={report ? `Base: ${(report.base_accuracy * 100).toFixed(1)}%` : 'Pending Colab evaluation'}
          icon={CheckSquare}
        />
        <MetricCard
          title="Latest Reward"
          value={latestReward}
          available={Boolean(latestReward) && hasDisplayData}
          subtitle={bestReward ? `Best reward: ${bestReward}` : 'A–E deterministic rules'}
          icon={Award}
        />
        <MetricCard
          title="Format Compliance"
          value={report ? `${(report.grpo_format_compliance * 100).toFixed(1)}%` : null}
          available={Boolean(report) && hasDisplayData}
          delta={report ? Number(report.format_compliance_delta_pp.toFixed(1)) : null}
          deltaSuffix=" pp"
          subtitle={report ? `Base: ${(report.base_format_compliance * 100).toFixed(1)}%` : 'Strict <think>/<answer>'}
          icon={FileCode2}
        />
        <MetricCard
          title="Total Training Steps"
          value={totalSteps !== null ? `${totalSteps} steps` : null}
          available={totalSteps !== null && hasDisplayData}
          subtitle={trainingLogs?.manifest?.gpu_name || 'Target: free Tesla T4 (Kaggle / Colab)'}
          icon={totalSteps !== null ? TrendingUp : Cpu}
        />
      </div>

      {/* Quick Navigation */}
      <Card title="Research Modules" subtitle="Navigate between training configuration, reasoning tests, and evaluation analytics">
        <div className="grid-4">
          {quickLinks.map((item) => {
            const Icon = item.icon;
            return (
              <Link
                key={item.to}
                to={item.to}
                className="pale-box card-interactive"
                style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between', gap: 10 }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <div className="metric-icon-box" style={{ width: 34, height: 34, background: '#ffffff' }}>
                    <Icon size={16} />
                  </div>
                  <ArrowRight size={15} color="#059669" />
                </div>
                <div>
                  <p style={{ margin: 0, fontSize: '0.84rem', fontWeight: 650, color: '#064e3b' }}>{item.title}</p>
                  <p style={{ margin: '3px 0 0', fontSize: '0.74rem', color: '#64748b' }}>{item.desc}</p>
                </div>
              </Link>
            );
          })}
        </div>
      </Card>

      {/* Reward Progression Chart */}
      <RewardCharts trainingLogs={trainingLogs} showDetailed={false} />

      {/* Recent Experiment History & Activity */}
      <div className="grid-2">
        <Card
          title="Recent Experiment History"
          subtitle="SQLite-persisted Colab GRPO runs"
          action={<Link to="/history" className="btn btn-secondary">View All</Link>}
        >
          {!recentSessions.length ? (
            <div className="pale-box" style={{ fontSize: '0.8rem', color: '#64748b', textAlign: 'center', padding: 24 }}>
              No experiments imported yet. Run the Google Colab notebook and import your artifacts below.
            </div>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Run ID</th>
                    <th>Steps</th>
                    <th>Best Reward</th>
                  </tr>
                </thead>
                <tbody className="mono">
                  {recentSessions.map((s) => (
                    <tr key={s.run_id}>
                      <td>{s.run_id}</td>
                      <td>{s.total_steps}</td>
                      <td style={{ color: '#059669', fontWeight: 600 }}>
                        {s.peak_reward !== null && s.peak_reward !== undefined ? Number(s.peak_reward).toFixed(3) : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>

        <Card title="Recent Training & Import Activity" subtitle="Latest Colab artifact import events">
          {!importEvents.length ? (
            <div className="pale-box" style={{ fontSize: '0.8rem', color: '#64748b', textAlign: 'center', padding: 24 }}>
              No import activity recorded yet. Imported <code className="inline-code">.zip</code> or{' '}
              <code className="inline-code">.json</code> files will appear here.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              {importEvents.map((ev) => (
                <div key={ev.id} className="pale-box" style={{ fontSize: '0.78rem' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                    <strong style={{ color: '#064e3b' }}>Colab Import #{ev.id}</strong>
                    <span className="mono" style={{ color: '#64748b', fontSize: '0.72rem' }}>
                      {ev.imported_at}
                    </span>
                  </div>
                  <span className="mono" style={{ color: '#475569', fontSize: '0.72rem' }}>
                    {ev.files.join(', ')}
                  </span>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>

      <ArtifactUploader filesStatus={systemStatus?.artifacts?.files} onUploaded={refresh} notify={notify} />
    </div>
  );
}
