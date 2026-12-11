import React from 'react';
import { BookOpen, Cpu, ExternalLink, Layers, ShieldCheck, Terminal } from 'lucide-react';
import ArtifactUploader from '../components/ArtifactUploader';
import { Card } from '../components/Card';

const OFFICIAL_COLAB_URL =
  'https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen2.5_%283B%29-GRPO.ipynb';

export default function TrainingStudioPage({ dataState, notify }) {
  const { systemStatus, refresh } = dataState;
  const rewardSpecs = systemStatus?.reward_specs || [];
  const trainingCompleted = Boolean(systemStatus?.artifacts?.training_completed);

  const steps = [
    {
      num: 'STEP 01',
      title: 'Upload Notebook to Google Colab',
      desc: 'Open training/notebooks/ReasonLab_Qwen25_3B_GRPO.ipynb in Google Colab and choose Runtime → T4 GPU.',
    },
    {
      num: 'STEP 02',
      title: 'Verify T4 Environment & Pins',
      desc: 'Sets UNSLOTH_VLLM_STANDBY=1 and installs vllm==0.11.2, transformers==4.57.6, and trl==0.22.2 (--no-deps).',
    },
    {
      num: 'STEP 03',
      title: 'Run Smoke Test → Full GRPO',
      desc: 'Start with RUN_MODE="smoke_test" (15 steps), then switch to "full" (250 steps) with GSM8K before/after eval.',
    },
    {
      num: 'STEP 04',
      title: 'Import reasonlab_artifacts.zip',
      desc: 'Download reasonlab_artifacts.zip from Colab and drop it into the Artifact Manager below.',
    },
  ];

  const configRows = [
    ['Primary Model', 'unsloth/Qwen2.5-3B-Instruct (4-bit QLoRA via Unsloth)'],
    ['Training Environment', 'Google Colab Free Tier · NVIDIA Tesla T4 (15 GB VRAM)'],
    ['LoRA Configuration', 'rank r=64, lora_alpha=64, use_gradient_checkpointing="unsloth"'],
    ['Rollout Engine', 'vLLM==0.11.2 (fast_inference=True, gpu_memory_utilization=0.6)'],
    ['GRPO Group Size', 'num_generations=4, gradient_accumulation_steps=4, max_seq_length=1024'],
    ['Optimizer & Schedule', 'paged_adamw_8bit · cosine LR=5e-6 · max_grad_norm=0.1 · seed=3407'],
    ['Dataset', 'openai/gsm8k (main) · train split for RL, held-out test slice for eval'],
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
      <div className="banner banner-mint">
        <div>
          <span className="badge badge-emerald">Colab Execution Required</span>
          <h3 style={{ margin: '8px 0 4px', fontSize: '0.98rem', color: '#064e3b' }}>
            Actual GRPO Training Runs in Google Colab (Tesla T4 GPU)
          </h3>
          <p style={{ margin: 0, fontSize: '0.82rem', color: '#475569' }}>
            Local laptops without a CUDA GPU cannot execute 3B-parameter vLLM + GRPO reinforcement learning.
            Run the verified notebook in Google Colab and import the exported zip archive below.
          </p>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center' }}>
          <span className={`badge ${trainingCompleted ? 'badge-emerald' : 'badge-neutral'}`}>
            Status: {trainingCompleted ? 'Artifacts Imported' : 'Awaiting Colab Run'}
          </span>
          <a
            href={OFFICIAL_COLAB_URL}
            target="_blank"
            rel="noreferrer"
            className="btn btn-primary"
          >
            Official Unsloth Reference
            <ExternalLink size={14} />
          </a>
        </div>
      </div>

      <div className="grid-3">
        <Card interactive>
          <div className="metric-icon-box" style={{ marginBottom: 12 }}>
            <Cpu size={18} />
          </div>
          <h4 className="card-title">GPU Requirements</h4>
          <p style={{ margin: '8px 0 0', fontSize: '0.8rem', color: '#475569', lineHeight: 1.6 }}>
            Requires at least <strong>15 GB VRAM</strong> (Google Colab Tesla T4). Uses{' '}
            <code className="inline-code">load_in_4bit=True</code> and{' '}
            <code className="inline-code">fp16=not is_bfloat16_supported()</code> for Turing GPUs.
          </p>
        </Card>

        <Card interactive>
          <div className="metric-icon-box" style={{ marginBottom: 12 }}>
            <Layers size={18} />
          </div>
          <h4 className="card-title">Unsloth PatchFastRL</h4>
          <p style={{ margin: '8px 0 0', fontSize: '0.8rem', color: '#475569', lineHeight: 1.6 }}>
            Executes <code className="inline-code">PatchFastRL(&quot;GRPO&quot;, FastLanguageModel)</code> before TRL
            imports so vLLM rollouts and LoRA gradient updates share GPU memory cleanly.
          </p>
        </Card>

        <Card interactive>
          <div className="metric-icon-box" style={{ marginBottom: 12 }}>
            <ShieldCheck size={18} />
          </div>
          <h4 className="card-title">Deterministic Rewards (A–E)</h4>
          <p style={{ margin: '8px 0 0', fontSize: '0.8rem', color: '#475569', lineHeight: 1.6 }}>
            Four independent rule-based Python reward functions (no <code className="inline-code">eval()</code>)
            combined cleanly up to <code className="inline-code">+4.5</code>.
          </p>
        </Card>
      </div>

      <Card title="Model, Dataset & Hyperparameter Configuration" subtitle="Defined in training/configs/grpo_qwen25_3b_t4.yaml">
        <div style={{ display: 'flex', flexDirection: 'column' }}>
          {configRows.map(([k, v]) => (
            <div
              key={k}
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                justifyContent: 'space-between',
                gap: 8,
                padding: '10px 0',
                borderBottom: '1px solid #eef2f0',
                fontSize: '0.82rem',
              }}
            >
              <span style={{ fontWeight: 600, color: '#1e293b' }}>{k}</span>
              <span className="inline-code">{v}</span>
            </div>
          ))}
        </div>
      </Card>

      <Card title="Deterministic Reward Function Specifications" subtitle="Exact rules passed into TRL GRPOTrainer">
        <div className="grid-2">
          {rewardSpecs.map((spec) => (
            <div key={spec.name} className="pale-box">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                <strong style={{ fontSize: '0.84rem', color: '#064e3b' }}>{spec.label}</strong>
                <span className="badge badge-emerald mono">
                  [{spec.min_score}, +{spec.max_score}]
                </span>
              </div>
              <p className="mono" style={{ margin: '0 0 6px', fontSize: '0.74rem', color: '#059669' }}>
                {spec.name}
              </p>
              <p style={{ margin: 0, fontSize: '0.78rem', color: '#475569' }}>{spec.description}</p>
            </div>
          ))}
        </div>
      </Card>

      <Card
        title="Colab Execution & Import Instructions"
        subtitle="Notebook location: training/notebooks/ReasonLab_Qwen25_3B_GRPO.ipynb"
        action={<BookOpen size={16} color="#059669" />}
      >
        <div className="grid-4" style={{ marginBottom: 16 }}>
          {steps.map((s) => (
            <div key={s.num} className="pale-box">
              <span className="mono" style={{ fontSize: '0.72rem', fontWeight: 700, color: '#059669' }}>
                {s.num}
              </span>
              <h4 style={{ margin: '6px 0 4px', fontSize: '0.82rem', color: '#064e3b' }}>{s.title}</h4>
              <p style={{ margin: 0, fontSize: '0.76rem', color: '#475569' }}>{s.desc}</p>
            </div>
          ))}
        </div>

        <pre className="code-block mono">
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, color: '#34d399', marginBottom: 8, fontFamily: 'Inter, sans-serif', fontWeight: 600 }}>
            <Terminal size={14} />
            Verified Colab T4 Initialization Snippet
          </div>
          {`os.environ["UNSLOTH_VLLM_STANDBY"] = "1"
from unsloth import FastLanguageModel, PatchFastRL, is_bfloat16_supported
PatchFastRL("GRPO", FastLanguageModel)
from trl import GRPOConfig, GRPOTrainer`}
        </pre>
      </Card>

      <ArtifactUploader filesStatus={systemStatus?.artifacts?.files} onUploaded={refresh} notify={notify} />
    </div>
  );
}
