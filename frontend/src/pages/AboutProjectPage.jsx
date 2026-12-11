import React from 'react';
import { Award, CheckCircle2, Cpu, Database, Layers, ShieldAlert } from 'lucide-react';
import { Card } from '../components/Card';

export default function AboutProjectPage() {
  const concepts = [
    {
      icon: Layers,
      title: 'What is GRPO?',
      body: 'Group Relative Policy Optimization (GRPO) removes the separate PPO value critic network. For each prompt, the policy generates a group of G candidate completions, scores them, and normalizes rewards relative to the group mean and standard deviation to compute policy advantages.',
    },
    {
      icon: Cpu,
      title: 'How Unsloth Helps',
      body: 'Unsloth PatchFastRL("GRPO", FastLanguageModel) shares 4-bit quantized weights and LoRA adapters between vLLM rollout generation and gradient updates, cutting VRAM usage so Qwen2.5-3B RL fits on a single free 15 GB Tesla T4 GPU.',
    },
    {
      icon: Award,
      title: 'What is a Reward Function?',
      body: 'Instead of an expensive learned reward model, ReasonLab AI uses 4 deterministic Python reward functions (Correctness, Format, Reasoning Structure, Numeric Answer) combined safely without eval() to score math accuracy and structured <think>/<answer> explanations.',
    },
    {
      icon: Database,
      title: 'Why GSM8K?',
      body: 'GSM8K (Grade School Math 8K) provides multi-step arithmetic word problems with exact #### ground-truth answers, enabling verifiable, zero-ambiguity reinforcement learning and reproducible Before-vs-After evaluation.',
    },
  ];

  const techStack = [
    ['Primary Model', 'unsloth/Qwen2.5-3B-Instruct (4-bit QLoRA)'],
    ['RL Framework', 'Hugging Face TRL (GRPOTrainer, trl==0.22.2) + Unsloth + vLLM (0.11.2)'],
    ['Training Hardware', 'Free Tesla T4 GPU on Kaggle (15 GB VRAM); Colab notebook also included'],
    ['Backend API', 'FastAPI + Pydantic v2 + SQLite (reasonlab.db)'],
    ['Frontend Dashboard', 'React + React Router + Plain CSS + Recharts + Lucide'],
  ];

  const integrityRules = [
    'All training runs occur on a free cloud Tesla T4 (Kaggle or Colab); never simulated locally.',
    '<think> blocks are explicitly generated user-visible mathematical explanations, not claims of accessing private model thoughts.',
    'If real Colab artifacts or live inference are absent, the UI displays honest empty states and HTTP 503 status.',
    'Illustrative Schema Preview mode is strictly isolated behind an amber ILLUSTRATIVE EXAMPLE ONLY banner.',
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
      <Card
        title="Project Objective & Internship Information"
        subtitle="SkillCraft Technology AI Engineering Internship – Task 05"
      >
        <p style={{ margin: 0, fontSize: '0.86rem', color: '#334155', lineHeight: 1.65 }}>
          <strong>ReasonLab AI</strong> is an end-to-end educational AI engineering platform built for{' '}
          <strong>SkillCraft Technology AI Engineering Internship – Task 05</strong>. Its objective is to
          demonstrate genuine reinforcement learning for mathematical reasoning using Group Relative Policy
          Optimization (GRPO) on <code className="inline-code">Qwen2.5-3B-Instruct</code>, paired with an
          honest evaluation pipeline and a production-grade React + FastAPI research dashboard.
        </p>
      </Card>

      <div className="grid-2">
        {concepts.map((c) => {
          const Icon = c.icon;
          return (
            <Card key={c.title} interactive>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
                <div className="metric-icon-box" style={{ width: 36, height: 36 }}>
                  <Icon size={17} />
                </div>
                <h3 className="card-title">{c.title}</h3>
              </div>
              <p style={{ margin: 0, fontSize: '0.82rem', color: '#475569', lineHeight: 1.6 }}>{c.body}</p>
            </Card>
          );
        })}
      </div>

      <div className="grid-2">
        <Card title="Project Architecture & Technology Stack">
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {techStack.map(([label, value]) => (
              <div key={label} className="pale-box" style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                <span style={{ fontSize: '0.72rem', fontWeight: 700, color: '#059669', textTransform: 'uppercase' }}>
                  {label}
                </span>
                <span style={{ fontSize: '0.8rem', color: '#1e293b' }}>{value}</span>
              </div>
            ))}
          </div>
        </Card>

        <Card
          title="Technical Integrity Guarantees"
          action={<ShieldAlert size={18} color="#059669" />}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            {integrityRules.map((rule) => (
              <div key={rule} style={{ display: 'flex', alignItems: 'flex-start', gap: 10, fontSize: '0.82rem', color: '#334155' }}>
                <CheckCircle2 size={16} color="#059669" style={{ flexShrink: 0, marginTop: 2 }} />
                <span>{rule}</span>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}
