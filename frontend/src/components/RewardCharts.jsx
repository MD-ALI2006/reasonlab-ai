import React from 'react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { LineChart as LineChartIcon } from 'lucide-react';
import { Card } from './Card';
import { EmptyState } from './EmptyState';

export default function RewardCharts({ trainingLogs, showDetailed = true }) {
  const steps = trainingLogs?.steps || [];
  if (!steps.length) {
    return (
      <div className="grid-2">
        <EmptyState
          icon={LineChartIcon}
          title="GRPO Total Reward Progression Unavailable"
          description="Real training curves appear automatically once training_logs.json is imported from Google Colab."
        />
        <EmptyState
          icon={LineChartIcon}
          title="Component Rewards & Policy Loss Unavailable"
          description="Per-function reward signals and training loss require an imported Colab GRPO training run."
        />
      </div>
    );
  }

  const chartData = steps.map((s) => ({
    step: s.step,
    reward_mean: s.reward_mean,
    reward_std: s.reward_std,
    loss: s.loss,
    kl: s.kl,
    completion_length: s.completion_length,
    gpu_memory_allocated_mb: s.gpu_memory_allocated_mb,
    correctness: s.reward_components?.correctness_reward_func ?? null,
    format: s.reward_components?.format_reward_func ?? null,
    reasoning: s.reward_components?.reasoning_structure_reward_func ?? null,
    numeric: s.reward_components?.numeric_answer_reward_func ?? null,
  }));

  // 10-step trailing moving averages make the noisy per-step GRPO signal readable.
  const MA_WINDOW = 10;
  const movingAverage = (key, i) => {
    const vals = chartData
      .slice(Math.max(0, i - MA_WINDOW + 1), i + 1)
      .map((d) => d[key])
      .filter((v) => typeof v === 'number' && Number.isFinite(v));
    return vals.length ? Number((vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(4)) : null;
  };
  chartData.forEach((d, i) => {
    d.reward_ma = movingAverage('reward_mean', i);
    d.correctness_ma = movingAverage('correctness', i);
    d.format_ma = movingAverage('format', i);
    d.reasoning_ma = movingAverage('reasoning', i);
    d.numeric_ma = movingAverage('numeric', i);
  });
  const rewardDomain = [(dataMin) => Math.min(0, Math.floor(dataMin)), 4.5];

  const tooltipStyle = {
    borderRadius: 12,
    border: '1px solid #dce5e0',
    boxShadow: '0 6px 16px rgba(6, 78, 59, 0.08)',
    fontSize: 12,
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div className="grid-2">
        <Card
          title="Total Reward vs. Training Steps"
          subtitle="Mean group reward per step and 10-step moving average (max +4.5)"
        >
          <div style={{ width: '100%', height: 280 }}>
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData} margin={{ top: 8, right: 16, left: -10, bottom: 16 }}>
                <defs>
                  <linearGradient id="emeraldRewardFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#10B981" stopOpacity={0.25} />
                    <stop offset="95%" stopColor="#10B981" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#e6f0eb" />
                <XAxis
                  dataKey="step"
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  label={{ value: 'Global Step', position: 'insideBottom', offset: -8, fontSize: 11, fill: '#64748b' }}
                />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} domain={rewardDomain} allowDecimals />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend verticalAlign="top" height={32} wrapperStyle={{ fontSize: 12 }} />
                <Area
                  type="monotone"
                  dataKey="reward_mean"
                  name="Per-step reward"
                  stroke="#6ee7b7"
                  strokeWidth={1}
                  fill="url(#emeraldRewardFill)"
                  isAnimationActive={false}
                />
                <Area
                  type="monotone"
                  dataKey="reward_ma"
                  name="10-step moving average"
                  stroke="#047857"
                  strokeWidth={3}
                  fill="none"
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card
          title="Correctness, Format & Reasoning Rewards"
          subtitle="Each reward component, 10-step moving average over training steps"
        >
          <div style={{ width: '100%', height: 280 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 8, right: 16, left: -10, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e6f0eb" />
                <XAxis
                  dataKey="step"
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  label={{ value: 'Global Step', position: 'insideBottom', offset: -8, fontSize: 11, fill: '#64748b' }}
                />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend verticalAlign="top" height={32} wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="correctness_ma" name="Correctness (+2.0)" stroke="#047857" strokeWidth={2.4} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="format_ma" name="Format (+1.0)" stroke="#10b981" strokeWidth={2.2} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="reasoning_ma" name="Reasoning (+1.0)" stroke="#0d9488" strokeWidth={2} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="numeric_ma" name="Numeric (+0.5)" stroke="#64748b" strokeWidth={1.8} strokeDasharray="4 4" dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {showDetailed && (
        <div className="grid-2">
          <Card
            title="Training Loss & KL Divergence"
            subtitle="GRPO policy optimization loss and reference policy KL divergence"
          >
            <div style={{ width: '100%', height: 250 }}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top: 8, right: 16, left: -10, bottom: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e6f0eb" />
                  <XAxis
                    dataKey="step"
                    tick={{ fontSize: 11, fill: '#64748b' }}
                    label={{ value: 'Global Step', position: 'insideBottom', offset: -8, fontSize: 11, fill: '#64748b' }}
                  />
                  <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend verticalAlign="top" height={32} wrapperStyle={{ fontSize: 12 }} />
                  <Line type="monotone" dataKey="loss" name="Training Loss" stroke="#059669" strokeWidth={2.2} dot={false} />
                  <Line type="monotone" dataKey="kl" name="KL Penalty" stroke="#0f766e" strokeWidth={1.8} strokeDasharray="3 3" dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card
            title="Response Length & T4 GPU Memory"
            subtitle="Mean completion tokens alongside allocated GPU VRAM (MB)"
          >
            <div style={{ width: '100%', height: 250 }}>
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={chartData} margin={{ top: 8, right: 16, left: -10, bottom: 16 }}>
                  <defs>
                    <linearGradient id="mintLengthFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#0d9488" stopOpacity={0.22} />
                      <stop offset="95%" stopColor="#0d9488" stopOpacity={0.02} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e6f0eb" />
                  <XAxis
                    dataKey="step"
                    tick={{ fontSize: 11, fill: '#64748b' }}
                    label={{ value: 'Global Step', position: 'insideBottom', offset: -8, fontSize: 11, fill: '#64748b' }}
                  />
                  <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend verticalAlign="top" height={32} wrapperStyle={{ fontSize: 12 }} />
                  <Area
                    type="monotone"
                    dataKey="completion_length"
                    name="Completion Tokens"
                    stroke="#0d9488"
                    strokeWidth={2.2}
                    fill="url(#mintLengthFill)"
                  />
                  <Line
                    type="monotone"
                    dataKey="gpu_memory_allocated_mb"
                    name="GPU Memory (MB)"
                    stroke="#047857"
                    strokeWidth={1.8}
                    dot={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}
