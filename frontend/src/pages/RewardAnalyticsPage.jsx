import React from 'react';
import { Award } from 'lucide-react';
import RewardCharts from '../components/RewardCharts';
import { Card } from '../components/Card';

export default function RewardAnalyticsPage({ dataState }) {
  const { trainingLogs, systemStatus } = dataState;
  const rewardSpecs = systemStatus?.reward_specs || [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
      <Card
        title="Deterministic GRPO Reward Functions (A–E, Max Score: +4.5)"
        subtitle="Rule-based reward signals scored deterministically across every group rollout"
        action={<Award size={18} color="#059669" />}
      >
        <div className="grid-4">
          {rewardSpecs.map((spec) => (
            <div key={spec.name} className="pale-box" style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                <strong style={{ fontSize: '0.8rem', color: '#064e3b' }}>{spec.label}</strong>
                <span className="badge badge-emerald mono" style={{ fontSize: '0.7rem' }}>
                  +{spec.max_score.toFixed(1)}
                </span>
              </div>
              <span className="mono" style={{ fontSize: '0.72rem', color: '#059669' }}>{spec.name}</span>
              <p style={{ margin: 0, fontSize: '0.76rem', color: '#475569', lineHeight: 1.5 }}>
                {spec.description}
              </p>
            </div>
          ))}
        </div>
      </Card>

      <RewardCharts trainingLogs={trainingLogs} showDetailed />
    </div>
  );
}
