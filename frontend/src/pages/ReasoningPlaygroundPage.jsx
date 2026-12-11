import React, { useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Eraser,
  FlaskConical,
  Play,
  Server,
  Sparkles,
  XCircle,
} from 'lucide-react';
import { api } from '../services/api';
import { Card } from '../components/Card';

const CHALLENGE_SUGGESTIONS = [
  {
    category: 'Arithmetic',
    question: 'A bakery bakes 48 croissants in the morning and 36 in the afternoon. If it sells 59 croissants, how many are left?',
    groundTruth: '25',
  },
  {
    category: 'Percentage',
    question: 'A jacket originally costs $120 and is discounted by 25%. What is the final sale price in dollars?',
    groundTruth: '90',
  },
  {
    category: 'Ratios',
    question: 'The ratio of red marbles to blue marbles in a jar is 3:5. If there are 24 red marbles, how many blue marbles are in the jar?',
    groundTruth: '40',
  },
  {
    category: 'Age Problem',
    question: 'Maya is 12 years old and her father is 3 times as old as she is. How old will her father be in 7 years?',
    groundTruth: '43',
  },
  {
    category: 'Word Problem',
    question: 'Janet’s ducks lay 16 eggs per day. She eats 3 for breakfast and bakes muffins with 4. She sells the rest at $2 per egg. How many dollars does she make daily?',
    groundTruth: '18',
  },
  {
    category: 'Multi-Step',
    question: 'A store buys 15 notebooks at $2 each and sells all of them for $4 each. After paying a $10 booth fee, what is the store net profit in dollars?',
    groundTruth: '20',
  },
];

export default function ReasoningPlaygroundPage({ dataState, notify }) {
  const inferenceStatus = dataState.systemStatus?.inference;
  const rewardSpecs = dataState.systemStatus?.reward_specs || [];

  const [question, setQuestion] = useState(CHALLENGE_SUGGESTIONS[4].question);
  const [groundTruth, setGroundTruth] = useState(CHALLENGE_SUGGESTIONS[4].groundTruth);
  const [useDemoMode, setUseDemoMode] = useState(false);

  const [solving, setSolving] = useState(false);
  const [solveResult, setSolveResult] = useState(null);
  const [solveError, setSolveError] = useState('');

  const [candidateCompletion, setCandidateCompletion] = useState(
    `<think>\nFirst, 16 - 3 - 4 = 9 eggs remain.\nThen 9 * 2 = 18 dollars daily.\n</think>\n\n<answer>\n18\n</answer>\n`
  );
  const [rewardResult, setRewardResult] = useState(null);
  const [scoring, setScoring] = useState(false);

  const modelReady = Boolean(inferenceStatus?.available);

  const handleSelectChallenge = (ch) => {
    setQuestion(ch.question);
    setGroundTruth(ch.groundTruth);
    setSolveResult(null);
    setSolveError('');
  };

  const handleSolve = async (e) => {
    e.preventDefault();
    if (!question.trim()) return;
    setSolving(true);
    setSolveError('');
    setSolveResult(null);
    try {
      const res = await api.solvePlayground(question, groundTruth || null, useDemoMode);
      setSolveResult(res);
      notify?.(
        res.model_ready
          ? 'Generated live GRPO model solution.'
          : 'Loaded explicit schema preview (not live inference).',
        'success'
      );
    } catch (err) {
      if (err.payload && typeof err.payload === 'object') {
        setSolveResult(err.payload);
      } else {
        setSolveError(err.message);
      }
      notify?.(err.message, 'error');
    } finally {
      setSolving(false);
    }
  };

  const handleClear = () => {
    setQuestion('');
    setGroundTruth('');
    setSolveResult(null);
    setSolveError('');
  };

  const handleScoreCompletion = async () => {
    if (!candidateCompletion.trim() || !groundTruth.trim()) return;
    setScoring(true);
    try {
      const res = await api.evaluateRewards(candidateCompletion, groundTruth);
      setRewardResult(res);
      notify?.(`Computed deterministic reward: ${res.total_reward.toFixed(2)} / 4.5`, 'success');
    } catch (err) {
      notify?.(err.message, 'error');
    } finally {
      setScoring(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
      {/* Model Solver Section */}
      <Card
        title={
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <Server size={16} color="#059669" />
            Mathematical Reasoning Solver
          </span>
        }
        subtitle="Submits questions to the trained GRPO model when connected, or clearly reports model-not-ready (HTTP 503)"
        action={
          modelReady ? (
            <span className="badge badge-emerald">
              <CheckCircle2 size={13} />
              Colab Model Connected
            </span>
          ) : (
            <span className="badge badge-neutral">
              <AlertCircle size={13} />
              Model Not Loaded Locally
            </span>
          )
        }
      >
        <div className="pale-box" style={{ marginBottom: 16, fontSize: '0.78rem', color: '#475569' }}>
          {inferenceStatus?.message || 'Checking live model status...'}
        </div>

        {/* 6 Challenge Categories */}
        <div style={{ marginBottom: 16 }}>
          <span className="field-label">Sample Mathematical Challenges (6 Categories)</span>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            {CHALLENGE_SUGGESTIONS.map((ch) => (
              <button
                key={ch.category}
                type="button"
                onClick={() => handleSelectChallenge(ch)}
                className="btn btn-secondary"
                style={{ padding: '6px 12px', fontSize: '0.76rem' }}
              >
                <Sparkles size={12} color="#059669" />
                {ch.category}
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={handleSolve} style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="grid-3">
            <div className="col-span-2">
              <label htmlFor="playground-question" className="field-label">
                Mathematical Question
              </label>
              <textarea
                id="playground-question"
                rows={3}
                className="textarea"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Enter a math problem..."
                required
              />
            </div>
            <div>
              <label htmlFor="playground-gt" className="field-label">
                Expected Answer (Optional)
              </label>
              <input
                id="playground-gt"
                type="text"
                className="input mono"
                value={groundTruth}
                onChange={(e) => setGroundTruth(e.target.value)}
                placeholder="e.g. 18"
              />
              <label
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                  marginTop: 10,
                  fontSize: '0.74rem',
                  color: '#475569',
                  cursor: 'pointer',
                }}
              >
                <input
                  type="checkbox"
                  checked={useDemoMode}
                  onChange={(e) => setUseDemoMode(e.target.checked)}
                />
                <span>Explicit Demo Format Preview</span>
              </label>
            </div>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: 10 }}>
            <button type="button" onClick={handleClear} className="btn btn-secondary">
              <Eraser size={14} />
              Clear Conversation
            </button>
            <button type="submit" disabled={solving || !question.trim()} className="btn btn-primary">
              <Play size={14} className={solving ? 'spin' : ''} />
              {solving ? 'Generating Solution...' : 'Solve Question'}
            </button>
          </div>
        </form>

        {solveError && (
          <div className="banner banner-rose" style={{ marginTop: 16, fontSize: '0.8rem' }}>
            <strong>Request Error:</strong> {solveError}
          </div>
        )}

        {solveResult && solveResult.source === 'unavailable' && (
          <div className="banner banner-amber" style={{ marginTop: 16, fontSize: '0.8rem' }}>
            <div>
              <strong>Trained Model Not Ready (HTTP 503):</strong> {solveResult.warning}
            </div>
          </div>
        )}

        {solveResult && solveResult.source !== 'unavailable' && (
          <div style={{ marginTop: 18, display: 'flex', flexDirection: 'column', gap: 12 }}>
            {solveResult.warning && (
              <div className="banner banner-amber" style={{ fontSize: '0.78rem' }}>
                <strong>Explicit Demo Mode:</strong> {solveResult.warning}
              </div>
            )}
            <div className="pale-box" style={{ background: '#ecfdf5', borderColor: '#a7f3d0' }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: 8, marginBottom: 10 }}>
                <span className="badge badge-solid-emerald">
                  Final Answer: <span className="mono">{solveResult.extracted_answer || '—'}</span>
                </span>
                <div style={{ display: 'flex', gap: 12, fontSize: '0.76rem', color: '#064e3b' }}>
                  <span>
                    Model: <strong>{solveResult.inference_metadata?.model_name || 'Schema Preview'}</strong>
                  </span>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                    <Clock size={13} />
                    {solveResult.inference_metadata?.latency_seconds !== undefined
                      ? `${solveResult.inference_metadata.latency_seconds}s`
                      : 'N/A'}
                  </span>
                </div>
              </div>
              <p className="field-label" style={{ marginBottom: 4 }}>Structured &lt;think&gt; Explanation</p>
              <pre className="mono" style={{ margin: 0, whiteSpace: 'pre-wrap', fontSize: '0.78rem', color: '#1e293b' }}>
                {solveResult.explanation || solveResult.raw_response}
              </pre>
            </div>
          </div>
        )}
      </Card>

      {/* Live Deterministic Reward Verifier */}
      <div className="grid-3">
        <div className="col-span-2">
          <Card
            title={
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                <FlaskConical size={16} color="#059669" />
                Deterministic GRPO Reward Verifier (Live Python Rules)
              </span>
            }
            subtitle="Test any candidate <think>/<answer> response against the exact rule-based GRPO reward functions"
          >
            <label htmlFor="candidate-completion" className="field-label">
              Candidate Completion (&lt;think&gt;...&lt;/think&gt; + &lt;answer&gt;...&lt;/answer&gt;)
            </label>
            <textarea
              id="candidate-completion"
              rows={7}
              className="textarea mono"
              value={candidateCompletion}
              onChange={(e) => setCandidateCompletion(e.target.value)}
            />
            <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: 12 }}>
              <button
                type="button"
                onClick={handleScoreCompletion}
                disabled={scoring || !candidateCompletion.trim() || !groundTruth.trim()}
                className="btn btn-primary"
              >
                <Play size={14} />
                {scoring ? 'Evaluating...' : 'Evaluate Deterministic Rewards'}
              </button>
            </div>
          </Card>
        </div>

        <Card title="Reward Breakdown" subtitle="Deterministic rules (zero eval())">
          {!rewardResult ? (
            <div className="pale-box" style={{ textAlign: 'center', padding: 24, fontSize: '0.78rem', color: '#64748b' }}>
              Click <strong>Evaluate Deterministic Rewards</strong> to score the completion against ground truth{' '}
              <code className="inline-code">{groundTruth || '—'}</code>.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div className="pale-box" style={{ background: '#ecfdf5', borderColor: '#a7f3d0', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div>
                  <span style={{ fontSize: '0.74rem', color: '#064e3b', fontWeight: 600 }}>Combined Reward</span>
                  <div className="mono" style={{ fontSize: '1.35rem', fontWeight: 700, color: '#064e3b' }}>
                    {rewardResult.total_reward.toFixed(2)} / {rewardResult.max_possible_reward.toFixed(1)}
                  </div>
                </div>
                {rewardResult.is_correct ? (
                  <span className="badge badge-solid-emerald">
                    <CheckCircle2 size={13} /> Exact Match
                  </span>
                ) : (
                  <span className="badge badge-rose">
                    <XCircle size={13} /> Mismatch
                  </span>
                )}
              </div>

              {rewardSpecs.map((spec) => {
                const val = rewardResult.scores?.[spec.name] ?? 0;
                const span = spec.max_score - spec.min_score;
                const pct = Math.max(0, Math.min(100, ((val - spec.min_score) / span) * 100));
                return (
                  <div key={spec.name}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.76rem', marginBottom: 4 }}>
                      <span style={{ fontWeight: 600, color: '#1e293b' }}>{spec.label}</span>
                      <span className="mono" style={{ fontWeight: 600, color: '#059669' }}>
                        {val.toFixed(2)} / {spec.max_score.toFixed(1)}
                      </span>
                    </div>
                    <div className="progress-track">
                      <div className="progress-fill" style={{ width: `${pct}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
