import React, { useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Download,
  Filter,
  GitCompareArrows,
  RefreshCw,
  XCircle,
} from 'lucide-react';
import { api } from '../services/api';
import { Card } from '../components/Card';
import { EmptyState } from '../components/EmptyState';

function RewardPill({ label, score, max }) {
  const positive = score > 0;
  return (
    <span className={`badge ${positive ? 'badge-emerald' : 'badge-neutral'}`} style={{ fontSize: '0.7rem' }}>
      <span>{label}</span>
      <span className="mono">
        {score.toFixed(2)}/{max}
      </span>
    </span>
  );
}

function ModelOutputPanel({ title, subtitle, response, extracted, correct, rewards, infTime, isAfter }) {
  return (
    <div
      className="pale-box"
      style={{
        background: isAfter ? '#f4fbf7' : '#f8fafc',
        borderColor: isAfter ? '#a7f3d0' : '#e2e8f0',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'space-between',
        gap: 12,
      }}
    >
      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, paddingBottom: 10, borderBottom: '1px solid #e2e8f0' }}>
          <div>
            <p style={{ margin: 0, fontSize: '0.82rem', fontWeight: 700, color: '#064e3b' }}>{title}</p>
            <p style={{ margin: 0, fontSize: '0.72rem', color: '#64748b' }}>{subtitle}</p>
          </div>
          {correct ? (
            <span className="badge badge-emerald">
              <CheckCircle2 size={13} />
              Correct ({extracted || '—'})
            </span>
          ) : (
            <span className="badge badge-rose">
              <XCircle size={13} />
              Incorrect ({extracted || 'no tag'})
            </span>
          )}
        </div>

        <pre
          className="mono"
          style={{
            margin: '10px 0 0',
            whiteSpace: 'pre-wrap',
            wordBreak: 'break-word',
            fontSize: '0.76rem',
            background: '#ffffff',
            border: '1px solid #e2e8f0',
            borderRadius: 10,
            padding: 12,
            maxHeight: 240,
            overflowY: 'auto',
          }}
        >
          {response}
        </pre>
      </div>

      {rewards && (
        <div style={{ paddingTop: 10, borderTop: '1px solid #e2e8f0' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem', marginBottom: 8 }}>
            <span style={{ color: '#64748b', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
              <Clock size={12} />
              {infTime !== undefined ? `${infTime.toFixed(2)}s` : '—'}
            </span>
            <span className="mono" style={{ fontWeight: 700, color: '#059669' }}>
              Total: {rewards.total_reward.toFixed(2)} / 4.50
            </span>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            <RewardPill label="Correctness" score={rewards.correctness_reward_func} max="2.0" />
            <RewardPill label="Format" score={rewards.format_reward_func} max="1.0" />
            <RewardPill label="Reasoning" score={rewards.reasoning_structure_reward_func} max="1.0" />
            <RewardPill label="Numeric" score={rewards.numeric_answer_reward_func} max="0.5" />
          </div>
        </div>
      )}
    </div>
  );
}

const VERDICT_BADGE = {
  improved: { label: 'Measured Improvement', cls: 'badge-emerald' },
  format_only_no_accuracy_gain: { label: 'Format Improved · Accuracy Flat', cls: 'badge-amber' },
  no_improvement: { label: 'No Measurable Improvement', cls: 'badge-neutral' },
  regressed: { label: 'Accuracy Regressed', cls: 'badge-rose' },
};

const OUTCOME_BADGE = {
  improved: { label: 'Improved by GRPO', cls: 'badge-solid-emerald' },
  preserved_correct: { label: 'Both Correct', cls: 'badge-emerald' },
  regressed: { label: 'Regressed', cls: 'badge-rose' },
  both_incorrect: { label: 'Both Incorrect', cls: 'badge-neutral' },
};

export default function ModelComparisonPage({ dataState, notify }) {
  const { evaluation, comparisons, filterBy, setFilterBy, viewMode, refresh } = dataState;
  const [recomputing, setRecomputing] = useState(false);

  const report = evaluation?.report || null;
  const baseRes = evaluation?.base_results || null;
  const grpoRes = evaluation?.grpo_results || null;
  const samples = comparisons?.samples || [];

  const handleRecompute = async () => {
    setRecomputing(true);
    try {
      const res = await api.runEvaluation();
      notify?.(`Recomputed comparison (${res.comparison_report.outcome_verdict}).`, 'success');
      refresh();
    } catch (err) {
      notify?.(err.message, 'error');
    } finally {
      setRecomputing(false);
    }
  };

  if (!report && !samples.length) {
    return (
      <EmptyState
        icon={GitCompareArrows}
        title="Model Evaluation & Comparison Not Yet Available"
        description="Run training/notebooks/ReasonLab_Qwen25_3B_GRPO.ipynb on Google Colab to generate base_model_results.json, grpo_model_results.json, comparison_report.json, and sample_comparisons.json."
        actionLabel="Go to Training Studio"
        actionTo="/training-studio"
      />
    );
  }

  const filters = [
    { id: 'all', label: 'All Samples' },
    { id: 'representative', label: 'Representative' },
    { id: 'improved', label: 'Improved by GRPO' },
    { id: 'preserved_correct', label: 'Both Correct' },
    { id: 'regressed', label: 'Regressed' },
    { id: 'both_incorrect', label: 'Both Incorrect' },
  ];

  const verdictStyle = VERDICT_BADGE[report?.outcome_verdict] || VERDICT_BADGE.no_improvement;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
      {report && (
        <Card
          title={`GSM8K Held-Out Evaluation (${report.total_questions} questions)`}
          subtitle="Identical greedy decoding (temperature=0.0) before and after GRPO"
          action={
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
              <span className={`badge ${verdictStyle.cls}`}>{verdictStyle.label}</span>
              {viewMode === 'real' && (
                <>
                  <button type="button" onClick={handleRecompute} disabled={recomputing} className="btn btn-secondary">
                    <RefreshCw size={13} className={recomputing ? 'spin' : ''} />
                    Recompute
                  </button>
                  <a href={api.getReportDownloadUrl('markdown')} className="btn btn-primary">
                    <Download size={13} />
                    Report (.md)
                  </a>
                </>
              )}
            </div>
          }
        >
          <div className="pale-box" style={{ display: 'flex', gap: 10, alignItems: 'flex-start', marginBottom: 16, fontSize: '0.82rem' }}>
            <AlertCircle size={16} color="#059669" style={{ flexShrink: 0, marginTop: 2 }} />
            <span>{report.honest_explanation}</span>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Base Model (Before)</th>
                  <th>GRPO Model (After)</th>
                  <th>Measured Delta</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>Exact-Match Accuracy</strong></td>
                  <td className="mono">
                    {(report.base_accuracy * 100).toFixed(1)}%
                    {baseRes ? ` (${baseRes.correct_answers}/${baseRes.total_questions})` : ''}
                  </td>
                  <td className="mono">
                    <strong>{(report.grpo_accuracy * 100).toFixed(1)}%</strong>
                    {grpoRes ? ` (${grpoRes.correct_answers}/${grpoRes.total_questions})` : ''}
                  </td>
                  <td className="mono" style={{ fontWeight: 700, color: report.accuracy_improvement_pp >= 0 ? '#059669' : '#be123c' }}>
                    {report.accuracy_improvement_pp >= 0 ? '+' : ''}
                    {report.accuracy_improvement_pp.toFixed(2)} pp
                  </td>
                </tr>
                <tr>
                  <td><strong>Strict Format Compliance</strong></td>
                  <td className="mono">{(report.base_format_compliance * 100).toFixed(1)}%</td>
                  <td className="mono"><strong>{(report.grpo_format_compliance * 100).toFixed(1)}%</strong></td>
                  <td className="mono" style={{ fontWeight: 700, color: '#059669' }}>
                    {report.format_compliance_delta_pp >= 0 ? '+' : ''}
                    {report.format_compliance_delta_pp.toFixed(2)} pp
                  </td>
                </tr>
                <tr>
                  <td><strong>Correctness Reward Mean</strong></td>
                  <td className="mono">{report.base_correctness_reward.toFixed(3)}</td>
                  <td className="mono"><strong>{report.grpo_correctness_reward.toFixed(3)}</strong></td>
                  <td className="mono">
                    {report.correctness_reward_delta >= 0 ? '+' : ''}
                    {report.correctness_reward_delta.toFixed(3)}
                  </td>
                </tr>
                <tr>
                  <td><strong>Average Response Length</strong></td>
                  <td className="mono">{report.base_avg_response_length_chars.toFixed(0)} chars</td>
                  <td className="mono">{report.grpo_avg_response_length_chars.toFixed(0)} chars</td>
                  <td className="mono">
                    {report.response_length_delta_chars >= 0 ? '+' : ''}
                    {report.response_length_delta_chars.toFixed(0)} chars
                  </td>
                </tr>
                <tr>
                  <td><strong>Average Inference Time</strong></td>
                  <td className="mono">{report.base_avg_inference_time_s.toFixed(3)} s</td>
                  <td className="mono">{report.grpo_avg_inference_time_s.toFixed(3)} s</td>
                  <td className="mono">
                    {report.inference_time_delta_s >= 0 ? '+' : ''}
                    {report.inference_time_delta_s.toFixed(3)} s
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </Card>
      )}

      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: '0.82rem', color: '#475569' }}>
          <Filter size={15} color="#059669" />
          <span>Showing <strong>{samples.length}</strong> comparison samples</span>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {filters.map((f) => (
            <button
              key={f.id}
              type="button"
              onClick={() => setFilterBy(f.id)}
              className={`btn ${filterBy === f.id ? 'btn-primary' : 'btn-secondary'}`}
              style={{ padding: '6px 12px', fontSize: '0.76rem' }}
            >
              {f.label}
            </button>
          ))}
        </div>
      </div>

      {samples.map((sample) => {
        const cat = OUTCOME_BADGE[sample.outcome_category] || OUTCOME_BADGE.both_incorrect;
        return (
          <Card key={sample.sample_id}>
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12, marginBottom: 16 }}>
              <div style={{ flex: 1, minWidth: 260 }}>
                <div style={{ display: 'flex', gap: 8, marginBottom: 8 }}>
                  <span className="badge badge-emerald mono">GSM8K #{sample.sample_id}</span>
                  <span className={`badge ${cat.cls}`}>{cat.label}</span>
                </div>
                <p style={{ margin: 0, fontSize: '0.9rem', fontWeight: 600, color: '#064e3b' }}>
                  {sample.question}
                </p>
              </div>
              <div className="badge badge-emerald" style={{ padding: '6px 12px' }}>
                Ground Truth: <strong className="mono">{sample.ground_truth}</strong>
              </div>
            </div>

            <div className="grid-2">
              <ModelOutputPanel
                title="Base Model (Before GRPO)"
                subtitle="unsloth/Qwen2.5-3B-Instruct"
                response={sample.base_response}
                extracted={sample.base_final_answer}
                correct={sample.base_correct}
                rewards={sample.base_rewards}
                infTime={sample.base_inference_time_s}
                isAfter={false}
              />
              <ModelOutputPanel
                title="GRPO Model (After Training)"
                subtitle="Qwen2.5-3B-GRPO (LoRA)"
                response={sample.grpo_response}
                extracted={sample.grpo_final_answer}
                correct={sample.grpo_correct}
                rewards={sample.grpo_rewards}
                infTime={sample.grpo_inference_time_s}
                isAfter
              />
            </div>
          </Card>
        );
      })}
    </div>
  );
}
